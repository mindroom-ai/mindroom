import {
  type Dispatch,
  type ReactNode,
  type SetStateAction,
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import {
  type Column,
  type ColumnDef,
  type SortingState,
  createSortedRowModel,
  rowSortingFeature,
  sortFn_alphanumeric,
  sortFn_basic,
  sortFn_text,
  tableFeatures,
  useTable,
} from "@tanstack/react-table";
import { useConfigStore } from "@/store/configStore";
import { SchemaSection } from "@/components/SchemaForm";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { EditorPanel } from "@/components/shared/EditorPanel";
import { showSaveFailureToastIfNeeded } from "@/components/shared";
import {
  ArrowUpDown,
  Copy,
  Pencil,
  Plus,
  Save,
  Settings,
  Trash2,
  X,
} from "lucide-react";
import { toast } from "@/components/ui/toaster";
import { Badge } from "@/components/ui/badge";
import {
  SERVICE_NAME_CHARACTERS,
  SERVICE_NAME_PATTERN,
} from "@/lib/serviceNames";
import {
  getPathValue,
  isPlainObject,
  setPathValue,
  type ConfigPath,
} from "@/lib/configSchema";
import { cn } from "@/lib/utils";
import { useUnsavedDraft } from "@/hooks/useUnsavedDraft";
import { ProviderLogo } from "./ProviderLogos";
import {
  getProviderInfo,
  getProviderList,
  isGitHubCopilotProvider,
} from "@/lib/providers";
import type {
  ModelConfig as ModelConfigType,
  ProviderType,
} from "@/types/config";

interface RowDraft {
  modelName: string;
  provider: string;
  modelId: string;
  displayName: string;
  icon: string;
  baseUrl: string;
  contextWindow: string;
  apiKey: string;
  selectedKeySourceModel: string;
  clearCustomKey: boolean;
}

interface KeyStatus {
  hasKey: boolean;
  source: string | null;
  maskedKey: string | null;
  // Stored service the key resolved from when it differs from the requested
  // one, e.g. a provider key saved under its env var name (ANTHROPIC_API_KEY).
  credentialService: string | null;
}

interface KeyDisplayInfo {
  hasKey: boolean;
  label: string;
  maskedKey: string | null;
  keyId: string | null;
  sourceLabel: string;
  copyable: boolean;
}

interface ModelRowData {
  modelName: string;
  displayName: string | null;
  icon: string | null;
  provider: string;
  providerName: string;
  modelId: string;
  openAIBaseUrl: string | null;
  contextWindow: number | null;
  keyDisplay: KeyDisplayInfo | null;
}

const EMPTY_DRAFT: RowDraft = {
  modelName: "",
  provider: "openrouter",
  modelId: "",
  displayName: "",
  icon: "",
  baseUrl: "",
  contextWindow: "",
  apiKey: "",
  selectedKeySourceModel: "",
  clearCustomKey: false,
};

const NONE_OPTION_VALUE = "__none__";

const KEY_BADGE_COLORS = [
  "bg-blue-500/10 text-blue-700 dark:text-blue-300 border-blue-500/25",
  "bg-emerald-500/10 text-emerald-700 dark:text-emerald-300 border-emerald-500/25",
  "bg-amber-500/10 text-amber-700 dark:text-amber-300 border-amber-500/25",
  "bg-rose-500/10 text-rose-700 dark:text-rose-300 border-rose-500/25",
  "bg-cyan-500/10 text-cyan-700 dark:text-cyan-300 border-cyan-500/25",
  "bg-lime-500/10 text-lime-700 dark:text-lime-300 border-lime-500/25",
  "bg-orange-500/10 text-orange-700 dark:text-orange-300 border-orange-500/25",
  "bg-teal-500/10 text-teal-700 dark:text-teal-300 border-teal-500/25",
  "bg-indigo-500/10 text-indigo-700 dark:text-indigo-300 border-indigo-500/25",
];

const NO_KEY_BADGE_COLOR =
  "bg-red-500/10 text-red-700 dark:text-red-300 border-red-500/25";
const DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1";

function hashString(value: string): number {
  let hash = 0;
  for (let index = 0; index < value.length; index += 1) {
    hash = (hash * 31 + value.charCodeAt(index)) % 2147483647;
  }
  return Math.abs(hash);
}

function getKeyBadgeColorClass(keyId: string | null): string {
  if (!keyId) {
    return NO_KEY_BADGE_COLOR;
  }
  return KEY_BADGE_COLORS[hashString(keyId) % KEY_BADGE_COLORS.length];
}

function providerToService(provider: string): string {
  return provider === "gemini" ? "google" : provider;
}

function sourceToLabel(source: string | null): string {
  if (source === "ui") {
    return "UI";
  }
  if (source) {
    return source;
  }
  return ".env";
}

function keySourceLabel(key: KeyStatus | null): string {
  if (!key?.hasKey) {
    return "Not set";
  }
  const label = sourceToLabel(key.source);
  return key.credentialService
    ? `${label}, saved as ${key.credentialService}`
    : label;
}

function getModelBaseUrl(modelConfig: {
  extra_kwargs?: Record<string, unknown>;
}): string | null {
  const extraKwargs = modelConfig.extra_kwargs;
  if (!extraKwargs) {
    return null;
  }
  const baseUrl = extraKwargs.base_url;
  if (typeof baseUrl !== "string") {
    return null;
  }
  const trimmed = baseUrl.trim();
  return trimmed || null;
}

function modelBaseUrlChanged(
  before: ModelConfigType,
  after: ModelConfigType,
): boolean {
  // The SDK can take its endpoint from client_params instead of the row's Base URL.
  const path: ConfigPath = ["extra_kwargs", "client_params", "base_url"];
  return (
    getModelBaseUrl(before) !== getModelBaseUrl(after) ||
    (getPathValue(before, path) ?? null) !== (getPathValue(after, path) ?? null)
  );
}

/** The paths of the leaf values that differ between two `extra_kwargs` maps. */
function changedPaths(
  previous: Record<string, unknown>,
  next: Record<string, unknown>,
): ConfigPath[] {
  return Object.keys({ ...previous, ...next }).flatMap((key): ConfigPath[] => {
    const [before, after] = [previous[key], next[key]];
    if (isPlainObject(before) && isPlainObject(after)) {
      return changedPaths(before, after).map((path) => [key, ...path]);
    }
    return JSON.stringify(before) === JSON.stringify(after) ? [] : [[key]];
  });
}

/** Keep neither the old key nor its trust tags, and only More settings set at `paths` during the edit. */
function keptOnProviderChange(
  modelConfig: ModelConfigType,
  paths: ConfigPath[],
): ModelConfigType {
  const { api_key: _apiKey, tags: _tags, ...kept } = modelConfig;
  const extraKwargs = modelConfig.extra_kwargs;
  if (extraKwargs) {
    kept.extra_kwargs = paths.reduce<Record<string, unknown>>((next, path) => {
      const value = getPathValue(extraKwargs, path);
      return value === undefined ? next : setPathValue(next, path, value);
    }, {});
  }
  return kept;
}

function isValidHttpUrl(value: string): boolean {
  try {
    const parsed = new URL(value);
    return parsed.protocol === "http:" || parsed.protocol === "https:";
  } catch {
    return false;
  }
}

function validateModelName(modelName: string): boolean {
  if (SERVICE_NAME_PATTERN.test(modelName)) {
    return true;
  }
  toast({
    title: "Error",
    description: `Model name can only include ${SERVICE_NAME_CHARACTERS}`,
    variant: "destructive",
  });
  return false;
}

function parseOptionalPositiveInteger(value: string): number | null {
  const trimmed = value.trim();
  if (!trimmed) {
    return null;
  }
  if (!/^\d+$/.test(trimmed)) {
    return Number.NaN;
  }
  const parsed = Number.parseInt(trimmed, 10);
  if (!Number.isSafeInteger(parsed) || parsed < 1) {
    return Number.NaN;
  }
  return parsed;
}

const MISSING_KEY_STATUS: KeyStatus = {
  hasKey: false,
  source: null,
  maskedKey: null,
  credentialService: null,
};

async function fetchKeyStatus(service: string): Promise<KeyStatus> {
  try {
    const res = await fetch(
      `/api/credentials/${service}/api-key?key_name=api_key`,
    );
    if (!res.ok) {
      return MISSING_KEY_STATUS;
    }

    const data = await res.json();
    const credentialService =
      typeof data.credential_service === "string" &&
      data.credential_service !== service
        ? data.credential_service
        : null;
    return {
      hasKey: data.has_key,
      source: data.source || null,
      maskedKey: data.masked_key || null,
      credentialService,
    };
  } catch {
    return MISSING_KEY_STATUS;
  }
}

async function fetchApiKeyValue(service: string): Promise<string | null> {
  try {
    const res = await fetch(
      `/api/credentials/${service}/api-key?key_name=api_key&include_value=true`,
    );
    if (!res.ok) {
      return null;
    }

    const data = await res.json();
    return data.api_key || null;
  } catch {
    return null;
  }
}

async function copyTextToClipboard(text: string): Promise<boolean> {
  if (typeof navigator !== "undefined" && navigator.clipboard?.writeText) {
    try {
      await navigator.clipboard.writeText(text);
      return true;
    } catch {
      // Fall back to document.execCommand below
    }
  }

  if (typeof document === "undefined") {
    return false;
  }

  const textarea = document.createElement("textarea");
  textarea.value = text;
  textarea.style.position = "fixed";
  textarea.style.opacity = "0";
  document.body.appendChild(textarea);
  textarea.focus();
  textarea.select();
  const copied = document.execCommand("copy");
  document.body.removeChild(textarea);
  return copied;
}

/** Whether config.yaml sets the model's own key, which the backend uses before the provider key. */
function hasConfigApiKey(modelConfig: ModelConfigType | undefined): boolean {
  const extraApiKey = modelConfig?.extra_kwargs?.api_key;
  return Boolean(
    modelConfig?.api_key?.trim() ||
    (typeof extraApiKey === "string" && extraApiKey.trim()),
  );
}

/** Describe the key a model uses when no new key is pasted or reused, in the backend's resolution order. */
function keyFallbackHint(
  keepsCustomKey: boolean,
  usesConfigKey: boolean,
  providerKey: KeyStatus | undefined,
  isGitHubCopilot: boolean,
): string {
  if (keepsCustomKey) {
    return "This model keeps its saved custom key.";
  }
  if (usesConfigKey) {
    return "No custom key provided. This model will use its config.yaml key.";
  }
  if (isGitHubCopilot) {
    return "Optional model token. Without it, Copilot uses the host token (from the environment or a token file) if configured, otherwise the host login.";
  }
  if (providerKey?.hasKey) {
    const maskedKey = providerKey.maskedKey ? ` ${providerKey.maskedKey}` : "";
    return `No custom key provided. This model will use the provider key (${keySourceLabel(providerKey)}${maskedKey}).`;
  }
  return "No custom key provided. This model will use the provider key (for example from .env) when available.";
}

function getKeyStatusDisplay(
  modelName: string,
  provider: string,
  usesConfigKey: boolean,
  modelKeys: Record<string, KeyStatus>,
  providerKeys: Record<string, KeyStatus>,
): KeyDisplayInfo | null {
  const { requiresApiKey } = getProviderInfo(provider);
  if (!requiresApiKey && !isGitHubCopilotProvider(provider)) {
    return null;
  }

  const modelKey = modelKeys[modelName];
  if (modelKey?.hasKey) {
    return {
      hasKey: true,
      label: "Custom key",
      maskedKey: modelKey.maskedKey,
      keyId: modelKey.maskedKey
        ? `key:${modelKey.maskedKey}`
        : `model:${modelName}`,
      sourceLabel: keySourceLabel(modelKey),
      copyable: true,
    };
  }

  if (usesConfigKey) {
    return {
      hasKey: true,
      label: "Config key",
      maskedKey: null,
      keyId: `config:${modelName}`,
      sourceLabel: "config.yaml",
      copyable: false,
    };
  }

  if (!requiresApiKey) {
    return null;
  }

  const providerKey = providerKeys[provider];
  if (providerKey?.hasKey) {
    return {
      hasKey: true,
      label: "Provider key",
      maskedKey: providerKey.maskedKey,
      keyId: providerKey.maskedKey
        ? `key:${providerKey.maskedKey}`
        : `provider:${provider}`,
      sourceLabel: keySourceLabel(providerKey),
      copyable: true,
    };
  }

  return {
    hasKey: false,
    label: "No API key",
    maskedKey: null,
    keyId: null,
    sourceLabel: keySourceLabel(null),
    copyable: false,
  };
}

const modelTableFeatures = tableFeatures({
  rowSortingFeature,
  sortedRowModel: createSortedRowModel(),
  sortFns: {
    alphanumeric: sortFn_alphanumeric,
    basic: sortFn_basic,
    text: sortFn_text,
  },
});

const SPLIT_DIGITS = /([0-9]+)/;

/**
 * Pick the sort function TanStack Table 8 picked on its own, so the models keep their order.
 * It sampled only the rows after the tenth, so with ten models or fewer it compared the raw values (case-sensitive,
 * `model-10` before `model-2`); past that, values with digits sort naturally and the rest ignore case.
 */
function sortFnFor<TValue>(
  rows: readonly ModelRowData[],
  value: (row: ModelRowData) => TValue,
): "alphanumeric" | "basic" | "text" {
  const sampled = rows.slice(10).map(value);
  if (
    sampled.some(
      (item) => typeof item === "string" && item.split(SPLIT_DIGITS).length > 1,
    )
  ) {
    return "alphanumeric";
  }
  return sampled.some((item) => typeof item === "string") ? "text" : "basic";
}

function SortableHeader({
  label,
  column,
}: {
  label: string;
  column: Column<typeof modelTableFeatures, ModelRowData, unknown>;
}) {
  return (
    <Button
      variant="ghost"
      className="h-auto px-0 py-0 font-medium hover:bg-transparent"
      onClick={() => column.toggleSorting(column.getIsSorted() === "asc")}
    >
      <span>{label}</span>
      <ArrowUpDown className="ml-1.5 h-3.5 w-3.5 opacity-60" />
    </Button>
  );
}

function renderTableValue<TContext>(
  renderer: ((context: TContext) => ReactNode) | ReactNode,
  context: TContext,
): ReactNode {
  if (typeof renderer === "function") {
    return renderer(context);
  }
  return renderer;
}

/**
 * ModelConfig keys this page renders by hand; More settings shows the rest.
 * API keys stay out of config.yaml: the page stores them as credentials.
 */
const MODEL_EDITOR_FIELDS = [
  "provider",
  "id",
  "display_name",
  "icon",
  "api_key",
  "context_window",
] as const;

function supportsModelApiSelection(provider: string): boolean {
  const normalizedProvider = provider.trim().toLowerCase();
  return normalizedProvider === "openai" || normalizedProvider === "openrouter";
}

/** Fields More settings leaves out because saving the row drops them for this provider. */
function modelEditorFields(provider: string): string[] {
  return [
    ...MODEL_EDITOR_FIELDS,
    ...(provider === "ollama" ? [] : ["host"]),
    ...(supportsModelApiSelection(provider) ? [] : ["api"]),
  ];
}

export function ModelConfig() {
  const {
    config,
    updateConfigValue,
    deleteModel,
    saveConfig,
    isLoading,
    loadedConfig,
  } = useConfigStore();

  const [providerKeys, setProviderKeys] = useState<Record<string, KeyStatus>>(
    {},
  );
  const [modelKeys, setModelKeys] = useState<Record<string, KeyStatus>>({});
  const [sorting, setSorting] = useState<SortingState>([
    { id: "provider", desc: false },
    { id: "modelName", desc: false },
  ]);

  const [rowDraft, setRowDraft] = useState<RowDraft | null>(null);
  // The model, row draft, and loaded config as they were when row editing
  // began, so Cancel can also undo More settings edits, Save only writes a
  // Base URL the row changed, and leaving the page asks only after a change.
  const [editingStart, setEditingStart] = useState<{
    config: ModelConfigType;
    draft: RowDraft;
    loadedConfig: typeof loadedConfig;
  } | null>(null);
  const editingRowId = editingStart?.draft.modelName ?? null;
  // The extra_kwargs paths More settings changed during this row edit; a
  // provider change drops the rest, which belong to the old provider.
  const [pathsSetInEdit, setPathsSetInEdit] = useState<ConfigPath[]>([]);
  const [isSavingRow, setIsSavingRow] = useState(false);

  const [isAddingRow, setIsAddingRow] = useState(false);
  const [newRowDraft, setNewRowDraft] = useState<RowDraft>(EMPTY_DRAFT);
  const [isSavingNewRow, setIsSavingNewRow] = useState(false);

  useUnsavedDraft(
    (rowDraft != null &&
      JSON.stringify(rowDraft) !== JSON.stringify(editingStart?.draft)) ||
      (isAddingRow &&
        JSON.stringify(newRowDraft) !== JSON.stringify(EMPTY_DRAFT)),
  );

  const models = useMemo(() => config?.models ?? {}, [config?.models]);

  const fetchAllKeyStatuses = useCallback(async () => {
    if (!config) {
      return;
    }

    const modelEntries = Object.entries(config.models);
    const uniqueProviders = [
      ...new Set(modelEntries.map(([_, model]) => model.provider)),
    ].filter(
      (provider) => provider !== "ollama" && !isGitHubCopilotProvider(provider),
    );

    const [providerResults, modelResults] = await Promise.all([
      Promise.all(
        uniqueProviders.map(async (provider) => {
          return [
            provider,
            await fetchKeyStatus(providerToService(provider)),
          ] as const;
        }),
      ),
      Promise.all(
        modelEntries
          .filter(([_, model]) => model.provider !== "ollama")
          .map(async ([modelName]) => {
            return [
              modelName,
              await fetchKeyStatus(`model:${modelName}`),
            ] as const;
          }),
      ),
    ]);

    const nextProviderKeys = Object.fromEntries(providerResults);
    const nextModelKeys = Object.fromEntries(modelResults);
    setProviderKeys(nextProviderKeys);
    setModelKeys(nextModelKeys);
  }, [config]);

  useEffect(() => {
    fetchAllKeyStatuses();
  }, [fetchAllKeyStatuses]);

  const saveModelApiKey = async (
    modelName: string,
    apiKey: string,
  ): Promise<boolean> => {
    try {
      const res = await fetch(`/api/credentials/model:${modelName}/api-key`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          service: `model:${modelName}`,
          api_key: apiKey,
          key_name: "api_key",
        }),
      });

      if (!res.ok) {
        throw new Error("Failed to save API key");
      }

      return true;
    } catch {
      toast({
        title: "Error",
        description: "Failed to save API key",
        variant: "destructive",
      });
      return false;
    }
  };

  const copyModelApiKey = async (
    targetModelName: string,
    sourceModelName: string,
  ): Promise<boolean> => {
    try {
      const res = await fetch(
        `/api/credentials/model:${targetModelName}/copy-from/model:${sourceModelName}`,
        { method: "POST" },
      );

      if (!res.ok) {
        throw new Error("Failed to copy API key");
      }

      return true;
    } catch {
      toast({
        title: "Error",
        description: "Failed to copy API key",
        variant: "destructive",
      });
      return false;
    }
  };

  const deleteModelApiKey = async (modelName: string): Promise<boolean> => {
    try {
      const res = await fetch(`/api/credentials/model:${modelName}`, {
        method: "DELETE",
      });
      if (!res.ok) {
        throw new Error("Failed to clear API key");
      }

      return true;
    } catch {
      toast({
        title: "Error",
        description: "Failed to clear API key",
        variant: "destructive",
      });
      return false;
    }
  };

  const getProviderScopedKeyModels = (
    provider: string,
    excludedModelNames: string[] = [],
  ) => {
    return Object.entries(models)
      .filter(
        ([modelName, modelConfig]) =>
          !excludedModelNames.includes(modelName) &&
          modelConfig.provider === provider &&
          modelKeys[modelName]?.hasKey,
      )
      .map(([modelName]) => ({
        modelName,
        maskedKey: modelKeys[modelName]?.maskedKey || null,
      }));
  };

  const copyApiKeyForRow = async (modelName: string, provider: string) => {
    const service = modelKeys[modelName]?.hasKey
      ? `model:${modelName}`
      : providerToService(provider);

    const apiKey = await fetchApiKeyValue(service);
    if (!apiKey) {
      toast({
        title: "Error",
        description: "API key is not available for copying",
        variant: "destructive",
      });
      return;
    }

    const copied = await copyTextToClipboard(apiKey);
    if (!copied) {
      toast({
        title: "Error",
        description: "Failed to copy API key",
        variant: "destructive",
      });
      return;
    }

    toast({ title: "Copied", description: `API key copied from ${service}` });
  };

  const startEditingRow = (row: ModelRowData) => {
    if (isAddingRow) {
      toast({
        title: "Finish adding first",
        description:
          "Save or cancel the new model row before editing another row.",
      });
      return;
    }
    if (editingRowId != null) {
      if (editingRowId !== row.modelName) {
        toast({
          title: "Finish current edit first",
          description:
            "Save or cancel the active row before editing another one.",
        });
      }
      return;
    }
    const draft: RowDraft = {
      modelName: row.modelName,
      provider: row.provider,
      modelId: row.modelId,
      displayName: row.displayName || "",
      icon: row.icon || "",
      baseUrl: row.openAIBaseUrl || "",
      contextWindow: row.contextWindow != null ? String(row.contextWindow) : "",
      apiKey: "",
      selectedKeySourceModel: "",
      clearCustomKey: false,
    };
    setEditingStart({ config: models[row.modelName], draft, loadedConfig });
    setRowDraft(draft);
  };

  const finishEditingRow = () => {
    setRowDraft(null);
    setEditingStart(null);
    setPathsSetInEdit([]);
  };

  const cancelEditingRow = () => {
    if (editingRowId != null && editingStart != null) {
      // A save since editing began committed the More settings edits, so
      // Cancel restores the committed model rather than the pre-edit one.
      const restored =
        loadedConfig === editingStart.loadedConfig
          ? editingStart.config
          : (loadedConfig?.models[editingRowId] ?? editingStart.config);
      if (JSON.stringify(models[editingRowId]) !== JSON.stringify(restored)) {
        updateConfigValue(["models", editingRowId], restored);
      }
    }
    finishEditingRow();
  };

  const startAddingRow = () => {
    if (editingRowId) {
      toast({
        title: "Finish current edit first",
        description: "Save or cancel the active row before adding a new model.",
      });
      return;
    }

    setIsAddingRow(true);
    setNewRowDraft({ ...EMPTY_DRAFT });
  };

  const cancelAddingRow = () => {
    setIsAddingRow(false);
    setNewRowDraft({ ...EMPTY_DRAFT });
  };

  const validateOpenAIBaseUrl = (
    draft: Pick<RowDraft, "provider" | "baseUrl">,
  ): { valid: true; value: string | null } | { valid: false } => {
    if (draft.provider !== "openai") {
      return { valid: true, value: null };
    }

    const normalizedBaseUrl = draft.baseUrl.trim();
    if (!normalizedBaseUrl) {
      return { valid: true, value: null };
    }

    if (!isValidHttpUrl(normalizedBaseUrl)) {
      toast({
        title: "Error",
        description: "Base URL must be a valid http(s) URL",
        variant: "destructive",
      });
      return { valid: false };
    }

    return { valid: true, value: normalizedBaseUrl };
  };

  const validateContextWindow = (
    rawContextWindow: string,
  ): { valid: true; value: number | null } | { valid: false } => {
    const contextWindow = parseOptionalPositiveInteger(rawContextWindow);
    if (contextWindow !== null && Number.isNaN(contextWindow)) {
      toast({
        title: "Error",
        description: "Context window must be a positive integer",
        variant: "destructive",
      });
      return { valid: false };
    }
    return { valid: true, value: contextWindow };
  };

  const handleSaveRow = async () => {
    if (!editingRowId || !rowDraft) {
      return;
    }

    const originalModelName = editingRowId;
    const targetModelName = rowDraft.modelName.trim();
    const targetModelId = rowDraft.modelId.trim();
    const originalModelConfig = models[originalModelName];

    if (!originalModelConfig) {
      return;
    }

    if (!targetModelName || !targetModelId) {
      toast({
        title: "Error",
        description: "Model name and model ID are required",
        variant: "destructive",
      });
      return;
    }

    if (!validateModelName(targetModelName)) {
      return;
    }

    if (originalModelName === "default" && targetModelName !== "default") {
      toast({
        title: "Error",
        description: "The default model name cannot be changed",
        variant: "destructive",
      });
      return;
    }

    if (targetModelName !== originalModelName && models[targetModelName]) {
      toast({
        title: "Error",
        description: "A model with this name already exists",
        variant: "destructive",
      });
      return;
    }

    const baseUrlValidation = validateOpenAIBaseUrl(rowDraft);
    if (!baseUrlValidation.valid) {
      return;
    }
    const normalizedBaseUrl = baseUrlValidation.value;
    const contextWindowValidation = validateContextWindow(
      rowDraft.contextWindow,
    );
    if (!contextWindowValidation.valid) {
      return;
    }
    const normalizedContextWindow = contextWindowValidation.value;

    setIsSavingRow(true);

    const renamed = targetModelName !== originalModelName;
    const providerChanged = rowDraft.provider !== originalModelConfig.provider;
    const hadCustomKey = Boolean(modelKeys[originalModelName]?.hasKey);
    const hasManualApiKey = Boolean(rowDraft.apiKey.trim());
    const hasKeyReuseSource = Boolean(rowDraft.selectedKeySourceModel);
    // A saved key belongs to the provider it was saved for.
    const clearsCustomKey = rowDraft.clearCustomKey || providerChanged;

    let keyOperationOk = true;
    let deletedOriginalKey = false;

    if (rowDraft.provider !== "ollama") {
      if (hasKeyReuseSource) {
        keyOperationOk = await copyModelApiKey(
          targetModelName,
          rowDraft.selectedKeySourceModel,
        );
      } else if (hasManualApiKey) {
        keyOperationOk = await saveModelApiKey(
          targetModelName,
          rowDraft.apiKey.trim(),
        );
      } else if (clearsCustomKey && hadCustomKey) {
        keyOperationOk = await deleteModelApiKey(originalModelName);
        deletedOriginalKey = true;
      } else if (renamed && hadCustomKey) {
        keyOperationOk = await copyModelApiKey(
          targetModelName,
          originalModelName,
        );
      }
    } else if (hadCustomKey) {
      keyOperationOk = await deleteModelApiKey(originalModelName);
      deletedOriginalKey = true;
    }

    // A renamed model's saved key must not stay behind under the old name.
    if (keyOperationOk && renamed && hadCustomKey && !deletedOriginalKey) {
      keyOperationOk = await deleteModelApiKey(originalModelName);
    }

    if (!keyOperationOk) {
      setIsSavingRow(false);
      return;
    }

    const nextModelConfig = {
      ...(providerChanged
        ? keptOnProviderChange(originalModelConfig, pathsSetInEdit)
        : originalModelConfig),
      provider: rowDraft.provider as ProviderType,
      id: targetModelId,
    };

    const normalizedDisplayName = rowDraft.displayName.trim();
    const normalizedIcon = rowDraft.icon.trim();
    if (normalizedDisplayName) {
      nextModelConfig.display_name = normalizedDisplayName;
    } else {
      delete nextModelConfig.display_name;
    }
    if (normalizedIcon) {
      nextModelConfig.icon = normalizedIcon;
    } else {
      delete nextModelConfig.icon;
    }

    const nextExtraKwargs = { ...(nextModelConfig.extra_kwargs ?? {}) };
    if (rowDraft.provider === "openai") {
      // More settings may have edited extra_kwargs; keep its base_url unless
      // the row's own Base URL input changed.
      if (rowDraft.baseUrl !== editingStart?.draft.baseUrl) {
        if (normalizedBaseUrl) {
          nextExtraKwargs.base_url = normalizedBaseUrl;
        } else {
          delete nextExtraKwargs.base_url;
        }
      }
    }
    if (!supportsModelApiSelection(rowDraft.provider)) {
      delete nextModelConfig.api;
    }
    if (Object.keys(nextExtraKwargs).length > 0) {
      nextModelConfig.extra_kwargs = nextExtraKwargs;
    } else {
      delete nextModelConfig.extra_kwargs;
    }
    if (modelBaseUrlChanged(originalModelConfig, nextModelConfig)) {
      delete nextModelConfig.tags;
    }
    if (normalizedContextWindow != null) {
      nextModelConfig.context_window = normalizedContextWindow;
    } else {
      delete nextModelConfig.context_window;
    }

    if (rowDraft.provider !== "ollama") {
      delete nextModelConfig.host;
    }

    // Replace the model so fields the row cleared are removed.
    updateConfigValue(["models", targetModelName], nextModelConfig);
    if (renamed) {
      deleteModel(originalModelName);
    }

    await fetchAllKeyStatuses();
    setIsSavingRow(false);
    finishEditingRow();

    toast({
      title: "Model Updated",
      description: renamed
        ? `Model ${originalModelName} renamed to ${targetModelName}`
        : `Model ${targetModelName} updated`,
    });
  };

  const handleSaveNewRow = async () => {
    const modelName = newRowDraft.modelName.trim();
    const modelId = newRowDraft.modelId.trim();

    if (!modelName || !modelId) {
      toast({
        title: "Error",
        description: "Model name and model ID are required",
        variant: "destructive",
      });
      return;
    }

    if (!validateModelName(modelName)) {
      return;
    }

    if (models[modelName]) {
      toast({
        title: "Error",
        description: "A model with this name already exists",
        variant: "destructive",
      });
      return;
    }

    const baseUrlValidation = validateOpenAIBaseUrl(newRowDraft);
    if (!baseUrlValidation.valid) {
      return;
    }
    const normalizedBaseUrl = baseUrlValidation.value;
    const contextWindowValidation = validateContextWindow(
      newRowDraft.contextWindow,
    );
    if (!contextWindowValidation.valid) {
      return;
    }
    const normalizedContextWindow = contextWindowValidation.value;

    setIsSavingNewRow(true);

    let keyOperationOk = true;
    if (newRowDraft.provider !== "ollama") {
      if (newRowDraft.selectedKeySourceModel) {
        keyOperationOk = await copyModelApiKey(
          modelName,
          newRowDraft.selectedKeySourceModel,
        );
      } else if (newRowDraft.apiKey.trim()) {
        keyOperationOk = await saveModelApiKey(
          modelName,
          newRowDraft.apiKey.trim(),
        );
      }
    }

    if (!keyOperationOk) {
      setIsSavingNewRow(false);
      return;
    }

    const nextModelConfig: {
      provider: ProviderType;
      id: string;
      display_name?: string;
      icon?: string;
      context_window?: number;
      extra_kwargs?: Record<string, unknown>;
    } = {
      provider: newRowDraft.provider as ProviderType,
      id: modelId,
    };
    const normalizedDisplayName = newRowDraft.displayName.trim();
    const normalizedIcon = newRowDraft.icon.trim();
    if (normalizedDisplayName) {
      nextModelConfig.display_name = normalizedDisplayName;
    }
    if (normalizedIcon) {
      nextModelConfig.icon = normalizedIcon;
    }
    if (newRowDraft.provider === "openai" && normalizedBaseUrl) {
      nextModelConfig.extra_kwargs = { base_url: normalizedBaseUrl };
    }
    if (normalizedContextWindow != null) {
      nextModelConfig.context_window = normalizedContextWindow;
    }

    updateConfigValue(["models", modelName], nextModelConfig);

    await fetchAllKeyStatuses();
    setIsSavingNewRow(false);
    cancelAddingRow();

    toast({
      title: "Model Added",
      description: `Model ${modelName} has been added`,
    });
  };

  const handleDeleteModel = (modelName: string) => {
    if (modelName === "default") {
      toast({
        title: "Cannot Delete",
        description: "The default model cannot be deleted",
        variant: "destructive",
      });
      return;
    }

    if (confirm(`Delete model "${modelName}"?`)) {
      deleteModel(modelName);
      toast({
        title: "Model Deleted",
        description: `Model ${modelName} has been removed`,
      });
    }
  };

  const handleSaveAllChanges = async () => {
    const result = await saveConfig();
    showSaveFailureToastIfNeeded(result);
  };

  const rows = useMemo<ModelRowData[]>(() => {
    return Object.entries(models).map(([modelName, modelConfig]) => {
      const keyDisplay = getKeyStatusDisplay(
        modelName,
        modelConfig.provider,
        hasConfigApiKey(modelConfig),
        modelKeys,
        providerKeys,
      );
      const openAIBaseUrl =
        modelConfig.provider === "openai" ? getModelBaseUrl(modelConfig) : null;

      return {
        modelName,
        displayName: modelConfig.display_name?.trim() || null,
        icon: modelConfig.icon?.trim() || null,
        provider: modelConfig.provider,
        providerName: getProviderInfo(modelConfig.provider).name,
        modelId: modelConfig.id,
        openAIBaseUrl,
        contextWindow: modelConfig.context_window ?? null,
        keyDisplay,
      };
    });
  }, [models, modelKeys, providerKeys]);

  const renderReadonlyKeyStatus = (
    keyDisplay: KeyDisplayInfo | null,
    modelName?: string,
    provider?: string,
  ) => {
    if (!keyDisplay) {
      return <span className="text-sm text-muted-foreground">N/A</span>;
    }

    return (
      <div className="space-y-1">
        <div className="flex items-center gap-1.5">
          <Badge
            variant="outline"
            className={cn(
              "text-xs",
              getKeyBadgeColorClass(
                keyDisplay.hasKey ? keyDisplay.keyId : null,
              ),
            )}
          >
            {keyDisplay.label}
            {keyDisplay.maskedKey && (
              <span className="ml-1 font-mono">{keyDisplay.maskedKey}</span>
            )}
          </Badge>
          {keyDisplay.copyable && modelName && provider && (
            <Button
              size="icon"
              variant="ghost"
              className="h-6 w-6"
              title="Copy API key"
              onClick={(event) => {
                event.stopPropagation();
                void copyApiKeyForRow(modelName, provider);
              }}
            >
              <Copy className="h-3.5 w-3.5" />
            </Button>
          )}
        </div>
        <p className="text-xs text-muted-foreground">
          Source:{" "}
          {keyDisplay.sourceLabel === ".env" ? (
            <code className="rounded bg-muted px-1 py-0.5 text-[10px]">
              .env
            </code>
          ) : (
            keyDisplay.sourceLabel
          )}
        </p>
      </div>
    );
  };

  const renderEditableApiCell = (
    draft: RowDraft,
    setDraft: Dispatch<SetStateAction<RowDraft>>,
    currentModelName?: string,
  ) => {
    const isGitHubCopilot = isGitHubCopilotProvider(draft.provider);
    if (!isGitHubCopilot && !getProviderInfo(draft.provider).requiresApiKey) {
      return (
        <span className="text-xs text-muted-foreground">
          No key needed for {getProviderInfo(draft.provider).name}
        </span>
      );
    }

    const providerKeyOptions = getProviderScopedKeyModels(
      draft.provider,
      currentModelName ? [currentModelName] : [],
    );

    const hasCustomKey = Boolean(
      currentModelName && modelKeys[currentModelName]?.hasKey,
    );
    const hasManualApiKey = Boolean(draft.apiKey.trim());
    const hasReuseSource = Boolean(draft.selectedKeySourceModel);
    const currentModelConfig = currentModelName
      ? models[currentModelName]
      : undefined;
    // Saving under another provider drops the saved key and saves the model
    // keptOnProviderChange keeps.
    const providerChanged =
      currentModelConfig !== undefined &&
      currentModelConfig.provider !== draft.provider;
    const isClearingCustomKey =
      hasCustomKey &&
      (draft.clearCustomKey || providerChanged) &&
      !hasManualApiKey &&
      !hasReuseSource;
    const providerFallbackKey = providerKeys[draft.provider];
    const usesConfigKey = hasConfigApiKey(
      providerChanged
        ? keptOnProviderChange(currentModelConfig, pathsSetInEdit)
        : currentModelConfig,
    );
    const currentStatus = currentModelName
      ? getKeyStatusDisplay(
          currentModelName,
          draft.provider,
          usesConfigKey,
          modelKeys,
          providerKeys,
        )
      : null;

    return (
      <div className="space-y-2" onClick={(event) => event.stopPropagation()}>
        {currentStatus && currentModelName && (
          <div className="space-y-1">
            {renderReadonlyKeyStatus(
              currentStatus,
              currentModelName,
              draft.provider,
            )}
            {hasCustomKey && !providerChanged && (
              <Button
                size="sm"
                variant={isClearingCustomKey ? "outline" : "ghost"}
                className={cn(
                  "h-7 px-2 text-xs",
                  isClearingCustomKey
                    ? "border-amber-500/40 text-amber-700 dark:text-amber-300"
                    : "text-destructive hover:text-destructive",
                )}
                onClick={() => {
                  setDraft((current) => ({
                    ...current,
                    clearCustomKey: !isClearingCustomKey,
                    apiKey: "",
                    selectedKeySourceModel: "",
                  }));
                }}
              >
                <X className="mr-1 h-3 w-3" />
                {isClearingCustomKey ? "Undo clear key" : "Clear custom key"}
              </Button>
            )}
            {isClearingCustomKey && (
              <p className="text-xs text-amber-700 dark:text-amber-300">
                {providerChanged
                  ? "Custom key will be removed on save because the provider changed."
                  : "Custom key will be removed on save."}
              </p>
            )}
          </div>
        )}

        <Input
          type="password"
          value={draft.apiKey}
          onChange={(event) => {
            const apiKey = event.target.value;
            setDraft((current) => ({
              ...current,
              apiKey,
              selectedKeySourceModel: "",
              clearCustomKey: false,
            }));
          }}
          placeholder="Paste new API key"
          className="h-8 text-xs"
        />

        {providerKeyOptions.length > 0 && (
          <Select
            value={draft.selectedKeySourceModel || NONE_OPTION_VALUE}
            onValueChange={(modelName) => {
              if (modelName === NONE_OPTION_VALUE) {
                setDraft((current) => ({
                  ...current,
                  selectedKeySourceModel: "",
                }));
                return;
              }

              setDraft((current) => ({
                ...current,
                selectedKeySourceModel: modelName,
                apiKey: "",
                clearCustomKey: false,
              }));
            }}
          >
            <SelectTrigger className="h-8 text-xs">
              <div className="flex items-center gap-1.5 truncate">
                <Copy className="h-3.5 w-3.5 shrink-0" />
                <span className="truncate">
                  {draft.selectedKeySourceModel
                    ? `Reuse key from ${draft.selectedKeySourceModel}`
                    : "Reuse from same provider"}
                </span>
              </div>
            </SelectTrigger>
            <SelectContent>
              <SelectItem value={NONE_OPTION_VALUE}>
                Do not reuse key
              </SelectItem>
              {providerKeyOptions.map((option) => (
                <SelectItem key={option.modelName} value={option.modelName}>
                  <div className="flex items-center gap-2">
                    <span>{option.modelName}</span>
                    {option.maskedKey && (
                      <span className="text-xs text-muted-foreground">
                        ({option.maskedKey})
                      </span>
                    )}
                  </div>
                </SelectItem>
              ))}
            </SelectContent>
          </Select>
        )}

        {!hasManualApiKey && !hasReuseSource && (
          <p className="text-xs text-muted-foreground">
            {keyFallbackHint(
              hasCustomKey && !isClearingCustomKey,
              usesConfigKey,
              providerFallbackKey,
              isGitHubCopilot,
            )}
          </p>
        )}
      </div>
    );
  };

  const renderOpenAIEndpointEditor = (
    draft: RowDraft,
    setDraft: Dispatch<SetStateAction<RowDraft>>,
  ) => {
    if (draft.provider !== "openai") {
      return null;
    }

    return (
      <div className="space-y-2" onClick={(event) => event.stopPropagation()}>
        <Input
          value={draft.baseUrl}
          onChange={(event) => {
            const baseUrl = event.target.value;
            setDraft((current) => ({ ...current, baseUrl }));
          }}
          onClick={(event) => event.stopPropagation()}
          placeholder={DEFAULT_OPENAI_BASE_URL}
          className="h-8 text-xs"
        />
        <p className="text-xs text-muted-foreground">
          Empty uses{" "}
          <code className="rounded bg-muted px-1 py-0.5 text-[10px]">
            OPENAI_BASE_URL
          </code>
          , else{" "}
          <code className="rounded bg-muted px-1 py-0.5 text-[10px]">
            {DEFAULT_OPENAI_BASE_URL}
          </code>
          .
        </p>
      </div>
    );
  };

  const renderContextWindowEditor = (
    draft: RowDraft,
    setDraft: Dispatch<SetStateAction<RowDraft>>,
  ) => {
    return (
      <div className="space-y-2" onClick={(event) => event.stopPropagation()}>
        <Input
          value={draft.contextWindow}
          onChange={(event) => {
            const contextWindow = event.target.value;
            setDraft((current) => ({ ...current, contextWindow }));
          }}
          onClick={(event) => event.stopPropagation()}
          placeholder="optional context window"
          inputMode="numeric"
          className="h-8 text-xs"
        />
        <p className="text-xs text-muted-foreground">
          Required for compaction-aware budgeting when the provider does not
          report it elsewhere.
        </p>
      </div>
    );
  };

  const renderMetadataEditor = (
    draft: RowDraft,
    setDraft: Dispatch<SetStateAction<RowDraft>>,
  ) => {
    return (
      <div
        className="grid gap-2 sm:grid-cols-2"
        onClick={(event) => event.stopPropagation()}
      >
        <label className="space-y-1 text-xs text-muted-foreground">
          <span>Display name</span>
          <Input
            value={draft.displayName}
            onChange={(event) => {
              const displayName = event.target.value;
              setDraft((current) => ({ ...current, displayName }));
            }}
            placeholder="Quick helper"
            className="h-8 text-xs text-foreground"
          />
        </label>
        <label className="space-y-1 text-xs text-muted-foreground">
          <span>Icon</span>
          <Input
            value={draft.icon}
            onChange={(event) => {
              const icon = event.target.value;
              setDraft((current) => ({ ...current, icon }));
            }}
            placeholder="icons/helper.png or mxc://server/media"
            className="h-8 text-xs text-foreground"
          />
        </label>
      </div>
    );
  };

  const columns: ColumnDef<typeof modelTableFeatures, ModelRowData>[] = [
    {
      accessorKey: "modelName",
      sortFn: sortFnFor(rows, (row) => row.modelName),
      header: ({ column }) => <SortableHeader label="Name" column={column} />,
      cell: ({ row }) => {
        const isEditing = editingRowId === row.original.modelName && rowDraft;
        if (!isEditing) {
          return (
            <div className="space-y-1">
              <span className="font-medium">
                {row.original.displayName || row.original.modelName}
              </span>
              {row.original.displayName && (
                <code className="block text-xs text-muted-foreground">
                  {row.original.modelName}
                </code>
              )}
            </div>
          );
        }

        return (
          <Input
            value={rowDraft.modelName}
            onChange={(event) => {
              const modelName = event.target.value;
              setRowDraft((current) =>
                current ? { ...current, modelName } : current,
              );
            }}
            onClick={(event) => event.stopPropagation()}
            disabled={row.original.modelName === "default"}
            className="h-8 text-xs"
          />
        );
      },
    },
    {
      id: "provider",
      accessorFn: (row) => row.providerName,
      sortFn: sortFnFor(rows, (row) => row.providerName),
      header: ({ column }) => (
        <SortableHeader label="Provider" column={column} />
      ),
      cell: ({ row }) => {
        const isEditing = editingRowId === row.original.modelName && rowDraft;
        if (!isEditing) {
          return (
            <div className="flex items-center gap-1.5">
              <ProviderLogo
                provider={row.original.provider}
                className="h-4 w-4"
              />
              <span>{row.original.providerName}</span>
            </div>
          );
        }

        return (
          <div onClick={(event) => event.stopPropagation()}>
            <Select
              value={rowDraft.provider}
              onValueChange={(provider) => {
                setRowDraft((current) =>
                  current
                    ? {
                        ...current,
                        provider,
                        apiKey: "",
                        selectedKeySourceModel: "",
                      }
                    : current,
                );
              }}
            >
              <SelectTrigger className="h-8 text-xs">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {getProviderList().map((provider) => (
                  <SelectItem key={provider.id} value={provider.id}>
                    <div className="flex items-center gap-2">
                      <ProviderLogo
                        provider={provider.id}
                        className="h-4 w-4"
                      />
                      <span>{provider.name}</span>
                    </div>
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          </div>
        );
      },
    },
    {
      accessorKey: "modelId",
      sortFn: sortFnFor(rows, (row) => row.modelId),
      header: ({ column }) => (
        <SortableHeader label="Model ID" column={column} />
      ),
      cell: ({ row }) => {
        const isEditing = editingRowId === row.original.modelName && rowDraft;
        if (!isEditing) {
          return (
            <div className="space-y-1">
              <code className="rounded bg-muted px-1.5 py-0.5 text-xs">
                {row.original.modelId}
              </code>
              {row.original.provider === "openai" &&
                row.original.openAIBaseUrl && (
                  <p className="text-xs text-muted-foreground">
                    Endpoint:{" "}
                    <code className="rounded bg-muted px-1 py-0.5 text-[10px]">
                      {row.original.openAIBaseUrl}
                    </code>
                  </p>
                )}
              {row.original.contextWindow != null && (
                <p className="text-xs text-muted-foreground">
                  Context window:{" "}
                  <code className="rounded bg-muted px-1 py-0.5 text-[10px]">
                    {row.original.contextWindow.toLocaleString()}
                  </code>
                </p>
              )}
            </div>
          );
        }

        return (
          <div className="space-y-2">
            <Input
              value={rowDraft.modelId}
              onChange={(event) => {
                const modelId = event.target.value;
                setRowDraft((current) =>
                  current ? { ...current, modelId } : current,
                );
              }}
              onClick={(event) => event.stopPropagation()}
              className="h-8 text-xs"
            />
            {renderMetadataEditor(
              rowDraft,
              setRowDraft as Dispatch<SetStateAction<RowDraft>>,
            )}
            {renderOpenAIEndpointEditor(
              rowDraft,
              setRowDraft as Dispatch<SetStateAction<RowDraft>>,
            )}
            {renderContextWindowEditor(
              rowDraft,
              setRowDraft as Dispatch<SetStateAction<RowDraft>>,
            )}
          </div>
        );
      },
    },
    {
      id: "apiKey",
      accessorFn: (row) => row.keyDisplay?.keyId || "",
      sortFn: sortFnFor(rows, (row) => row.keyDisplay?.keyId || ""),
      header: ({ column }) => (
        <SortableHeader label="API Key" column={column} />
      ),
      cell: ({ row }) => {
        const isEditing = editingRowId === row.original.modelName && rowDraft;
        if (!isEditing) {
          return renderReadonlyKeyStatus(
            row.original.keyDisplay,
            row.original.modelName,
            row.original.provider,
          );
        }

        return renderEditableApiCell(
          rowDraft,
          setRowDraft as Dispatch<SetStateAction<RowDraft>>,
          row.original.modelName,
        );
      },
    },
    {
      id: "actions",
      header: () => <span className="font-medium">Actions</span>,
      enableSorting: false,
      cell: ({ row }) => {
        const isEditing = editingRowId === row.original.modelName;

        if (isEditing) {
          return (
            <div
              className="flex justify-end gap-1"
              onClick={(event) => event.stopPropagation()}
            >
              <Button
                size="sm"
                onClick={handleSaveRow}
                disabled={isSavingRow}
                className="h-7 px-2 text-xs"
              >
                Save
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={cancelEditingRow}
                disabled={isSavingRow}
                className="h-7 px-2 text-xs"
              >
                Cancel
              </Button>
            </div>
          );
        }

        return (
          <div
            className="flex justify-end gap-1"
            onClick={(event) => event.stopPropagation()}
          >
            <Button
              size="icon"
              variant="ghost"
              onClick={() => startEditingRow(row.original)}
              className="h-7 w-7"
              title="Edit"
            >
              <Pencil className="h-3.5 w-3.5" />
            </Button>
            {row.original.modelName !== "default" && (
              <Button
                size="icon"
                variant="ghost"
                onClick={() => handleDeleteModel(row.original.modelName)}
                className="h-7 w-7 hover:bg-destructive/10"
                title="Delete"
              >
                <Trash2 className="h-3.5 w-3.5 text-destructive" />
              </Button>
            )}
          </div>
        );
      },
    },
  ];

  const table = useTable({
    features: modelTableFeatures,
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
  });

  if (!config) {
    return null;
  }

  return (
    <EditorPanel
      icon={Settings}
      title="Model Configuration"
      isDirty={false}
      isBusy={Object.entries(models).some(
        ([name, model]) =>
          model.provider !== "ollama" &&
          (!modelKeys[name] ||
            (!isGitHubCopilotProvider(model.provider) &&
              !providerKeys[model.provider])),
      )}
      onSave={handleSaveAllChanges}
      onDelete={() => {}}
      showActions={false}
      disableSave={isLoading}
      className="h-full"
    >
      <div className="space-y-4">
        <div className="flex justify-end">
          <Button
            onClick={startAddingRow}
            variant="outline"
            size="sm"
            disabled={isAddingRow}
          >
            <Plus className="mr-1.5 h-4 w-4" />
            Add Model
          </Button>
        </div>

        <div className="rounded-lg border">
          <div
            className="overflow-x-auto"
            data-testid="models-table-scroll-container"
          >
            <table className="w-full min-w-[840px] text-sm">
              <thead>
                {table.getHeaderGroups().map((headerGroup) => (
                  <tr key={headerGroup.id} className="border-b bg-muted/50">
                    {headerGroup.headers.map((header) => (
                      <th
                        key={header.id}
                        className={cn(
                          "px-4 py-2.5 text-left align-middle",
                          header.column.id === "actions"
                            ? "w-40 text-right"
                            : "",
                        )}
                      >
                        {header.isPlaceholder
                          ? null
                          : renderTableValue(
                              header.column.columnDef.header,
                              header.getContext(),
                            )}
                      </th>
                    ))}
                  </tr>
                ))}
              </thead>

              <tbody>
                {isAddingRow && (
                  <tr className="border-b bg-muted/20">
                    <td className="px-4 py-2.5 align-middle">
                      <Input
                        value={newRowDraft.modelName}
                        onChange={(event) => {
                          const modelName = event.target.value;
                          setNewRowDraft((current) => ({
                            ...current,
                            modelName,
                          }));
                        }}
                        className="h-8 text-xs"
                        placeholder="model name"
                      />
                    </td>
                    <td className="px-4 py-2.5 align-middle">
                      <Select
                        value={newRowDraft.provider}
                        onValueChange={(provider) => {
                          setNewRowDraft((current) => ({
                            ...current,
                            provider,
                            apiKey: "",
                            selectedKeySourceModel: "",
                            baseUrl:
                              provider === "openai" ? current.baseUrl : "",
                          }));
                        }}
                      >
                        <SelectTrigger className="h-8 text-xs">
                          <SelectValue />
                        </SelectTrigger>
                        <SelectContent>
                          {getProviderList().map((provider) => (
                            <SelectItem key={provider.id} value={provider.id}>
                              <div className="flex items-center gap-2">
                                <ProviderLogo
                                  provider={provider.id}
                                  className="h-4 w-4"
                                />
                                <span>{provider.name}</span>
                              </div>
                            </SelectItem>
                          ))}
                        </SelectContent>
                      </Select>
                    </td>
                    <td className="px-4 py-2.5 align-middle">
                      <div className="space-y-2">
                        <Input
                          value={newRowDraft.modelId}
                          onChange={(event) => {
                            const modelId = event.target.value;
                            setNewRowDraft((current) => ({
                              ...current,
                              modelId,
                            }));
                          }}
                          className="h-8 text-xs"
                          placeholder="provider model id"
                        />
                        {renderMetadataEditor(newRowDraft, setNewRowDraft)}
                        {renderOpenAIEndpointEditor(
                          newRowDraft,
                          setNewRowDraft,
                        )}
                        {renderContextWindowEditor(newRowDraft, setNewRowDraft)}
                      </div>
                    </td>
                    <td className="px-4 py-2.5 align-middle">
                      {renderEditableApiCell(newRowDraft, setNewRowDraft)}
                    </td>
                    <td className="px-4 py-2.5 align-middle text-right">
                      <div className="flex justify-end gap-1">
                        <Button
                          size="sm"
                          onClick={handleSaveNewRow}
                          disabled={isSavingNewRow}
                          className="h-7 px-2 text-xs"
                        >
                          Add
                        </Button>
                        <Button
                          size="sm"
                          variant="outline"
                          onClick={cancelAddingRow}
                          disabled={isSavingNewRow}
                          className="h-7 px-2 text-xs"
                        >
                          Cancel
                        </Button>
                      </div>
                    </td>
                  </tr>
                )}

                {table.getRowModel().rows.length === 0 ? (
                  <tr>
                    <td
                      colSpan={5}
                      className="px-4 py-6 text-center text-sm text-muted-foreground"
                    >
                      No models configured.
                    </td>
                  </tr>
                ) : (
                  table.getRowModel().rows.map((row) => {
                    const isEditing = editingRowId === row.original.modelName;
                    return (
                      <tr
                        key={row.id}
                        onClick={() => startEditingRow(row.original)}
                        className={cn(
                          "border-b transition-colors last:border-b-0",
                          isEditing
                            ? "bg-muted/20"
                            : "cursor-pointer hover:bg-muted/30",
                        )}
                      >
                        {row.getAllCells().map((cell) => (
                          <td
                            key={cell.id}
                            className={cn(
                              "px-4 py-2.5 align-middle",
                              cell.column.id === "actions" ? "text-right" : "",
                            )}
                          >
                            {renderTableValue(
                              cell.column.columnDef.cell,
                              cell.getContext(),
                            )}
                          </td>
                        ))}
                      </tr>
                    );
                  })
                )}
              </tbody>
            </table>
          </div>
        </div>

        {editingRowId != null &&
          rowDraft != null &&
          models[editingRowId] != null && (
            <SchemaSection
              title={`More settings for ${editingRowId}`}
              definition="ModelConfig"
              value={models[editingRowId]}
              path={["models", editingRowId]}
              exclude={modelEditorFields(rowDraft.provider)}
              onFieldChange={(key, next) => {
                if (key === "extra_kwargs" || key === "host") {
                  const model = models[editingRowId];
                  if (key === "extra_kwargs") {
                    const changed = changedPaths(
                      model.extra_kwargs ?? {},
                      isPlainObject(next) ? next : {},
                    );
                    setPathsSetInEdit((current) => [...current, ...changed]);
                  }
                  // Save All Changes can commit More settings without saving the row first.
                  const updated = setPathValue(model, [key], next);
                  if (
                    model.tags &&
                    ((updated.host ?? null) !== (model.host ?? null) ||
                      modelBaseUrlChanged(model, updated))
                  ) {
                    delete updated.tags;
                    updateConfigValue(["models", editingRowId], updated);
                    return;
                  }
                }
                updateConfigValue(["models", editingRowId, key], next);
              }}
            />
          )}

        <Button
          onClick={() => void handleSaveAllChanges()}
          variant="default"
          className="w-full"
          disabled={isLoading}
        >
          <Save className="mr-2 h-4 w-4" />
          Save All Changes
        </Button>
      </div>
    </EditorPanel>
  );
}
