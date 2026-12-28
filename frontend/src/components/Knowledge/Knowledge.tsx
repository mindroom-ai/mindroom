import {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ChangeEvent,
  type DragEvent,
} from "react";
import {
  type ColumnDef,
  flexRender,
  tableFeatures,
  useTable,
} from "@tanstack/react-table";
import { apiErrorMessageFromResponse, API_ENDPOINTS } from "@/lib/api";
import { cn } from "@/lib/utils";
import { useConfigStore, type SaveConfigResult } from "@/store/configStore";
import { SchemaSection } from "@/components/SchemaForm";
import type { KnowledgeBaseConfig, KnowledgeGitConfig } from "@/types/config";
import { useToast } from "@/components/ui/use-toast";
import { useUnsavedDraft } from "@/hooks/useUnsavedDraft";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Checkbox } from "@/components/ui/checkbox";
import { Input } from "@/components/ui/input";
import { ParsedInput, ParsedTextarea } from "@/components/shared/ParsedInput";
import { Textarea } from "@/components/ui/textarea";
import {
  FolderOpen,
  GitBranch,
  Plus,
  RefreshCw,
  Search,
  Trash2,
  Upload,
} from "lucide-react";

type KnowledgeSourceType = "local" | "git";
type KnowledgeAccessMode = "semantic" | "files";

interface KnowledgeFile {
  name: string;
  path: string;
  size: number;
  modified: string;
  type: string;
}

interface KnowledgeStatus {
  base_id: string;
  description?: string;
  folder_path: string;
  watch: boolean;
  mode?: KnowledgeAccessMode;
  file_count: number;
  indexed_count: number;
  refreshing?: boolean;
  refresh_state?: "none" | "stale" | "refreshing" | "refresh_failed";
  last_error?: string | null;
  file_listing_degraded?: boolean;
  file_listing_error?: string | null;
  git?: {
    repo_url: string;
    branch: string;
    lfs: boolean;
    syncing: boolean;
    repo_present: boolean;
    initial_sync_complete: boolean;
    last_successful_sync_at: string | null;
    last_successful_commit: string | null;
    last_error: string | null;
  };
}

interface KnowledgeFilesResponse {
  base_id: string;
  files: KnowledgeFile[];
  total_size: number;
  file_count: number;
  file_listing_degraded?: boolean;
  file_listing_error?: string | null;
}

interface KnowledgeSnapshot {
  baseId: string;
  status: KnowledgeStatus;
  files: KnowledgeFile[];
  totalSize: number;
}

const EMPTY_FILES: KnowledgeFile[] = [];
const MIN_CHUNK_SIZE = 128;
const DEFAULT_CHUNK_SIZE = 5000;
const DEFAULT_CHUNK_OVERLAP = 0;

const DEFAULT_BASE_SETTINGS: KnowledgeBaseConfig = {
  mode: "semantic",
  description: "",
  path: "./knowledge_docs/default",
  watch: true,
  chunk_size: DEFAULT_CHUNK_SIZE,
  chunk_overlap: DEFAULT_CHUNK_OVERLAP,
};

const DEFAULT_GIT_SETTINGS: KnowledgeGitConfig = {
  repo_url: "",
  branch: "main",
  poll_interval_seconds: 300,
  lfs: false,
  sync_timeout_seconds: 3600,
  skip_hidden: true,
};
const REDACTED_CREDENTIALS_SENTINEL = "***";

/** The "Create Knowledge Base" form. */
interface NewBaseForm {
  name: string;
  description: string;
  sourceType: KnowledgeSourceType;
  mode: KnowledgeAccessMode;
  path: string;
  git: KnowledgeGitConfig;
}

const EMPTY_NEW_BASE: NewBaseForm = {
  name: "",
  description: "",
  sourceType: "local",
  mode: "semantic",
  path: "",
  git: DEFAULT_GIT_SETTINGS,
};

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  if (bytes < 1024 * 1024 * 1024)
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(1)} GB`;
}

function formatModifiedDate(value: string): string {
  const date = new Date(value);
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString();
}

function stripPathParams(pathname: string): string {
  return pathname.split(";", 1)[0] ?? "";
}

function stripFallbackPathParams(value: string): string {
  return value.replace(
    /^([a-z][a-z0-9+.-]*:\/\/[^/\s?#]*)(\/[^?#;]*);[^?#]*/i,
    "$1$2",
  );
}

function redactUrlCredentials(value: string): string {
  try {
    const parsed = new URL(value);
    const authority =
      parsed.username || parsed.password
        ? `${REDACTED_CREDENTIALS_SENTINEL}@${parsed.host}`
        : parsed.host;
    return `${parsed.protocol}//${authority}${stripPathParams(parsed.pathname)}`;
  } catch {
    const withoutQueryOrFragment = stripFallbackPathParams(
      value.replace(/[?#].*$/, ""),
    );
    return withoutQueryOrFragment.replace(
      /^([a-z][a-z0-9+.-]*:\/\/)([^@\s/?#]+)@/i,
      `$1${REDACTED_CREDENTIALS_SENTINEL}@`,
    );
  }
}

function defaultPathForBase(baseName: string): string {
  return `./knowledge_docs/${baseName}`;
}

function fileModePathPlaceholder(baseName: string): string {
  return `\${MINDROOM_STORAGE_PATH}/agents/<agent>/workspace/knowledge/${baseName}`;
}

function sourceTypeForBase(config?: KnowledgeBaseConfig): KnowledgeSourceType {
  return config?.git ? "git" : "local";
}

const branchOrMain = (text: string) => text.trim() || "main";

function secondsAtLeastFive(text: string): number {
  const seconds = Number.parseInt(text, 10);
  return Number.isNaN(seconds) || seconds < 5 ? 5 : seconds;
}

function defaultGitSettings(
  gitConfig?: KnowledgeGitConfig,
): KnowledgeGitConfig {
  return {
    ...DEFAULT_GIT_SETTINGS,
    ...gitConfig,
  };
}

function normalizeChunking(
  chunkSize: number | undefined,
  chunkOverlap: number | undefined,
): Pick<KnowledgeBaseConfig, "chunk_size" | "chunk_overlap"> {
  const nextChunkSize =
    typeof chunkSize === "number" && Number.isFinite(chunkSize)
      ? Math.max(MIN_CHUNK_SIZE, Math.trunc(chunkSize))
      : DEFAULT_CHUNK_SIZE;
  const requestedOverlap =
    typeof chunkOverlap === "number" && Number.isFinite(chunkOverlap)
      ? Math.max(0, Math.trunc(chunkOverlap))
      : DEFAULT_CHUNK_OVERLAP;
  return {
    chunk_size: nextChunkSize,
    chunk_overlap: Math.min(requestedOverlap, nextChunkSize - 1),
  };
}

function normalizeGitConfig(gitConfig: KnowledgeGitConfig): KnowledgeGitConfig {
  const repoUrl = gitConfig.repo_url.trim();
  return {
    repo_url: repoUrl,
    branch: gitConfig.branch,
    poll_interval_seconds:
      typeof gitConfig.poll_interval_seconds === "number" &&
      gitConfig.poll_interval_seconds >= 5
        ? gitConfig.poll_interval_seconds
        : DEFAULT_GIT_SETTINGS.poll_interval_seconds,
    credentials_service: gitConfig.credentials_service,
    lfs: gitConfig.lfs ?? DEFAULT_GIT_SETTINGS.lfs,
    sync_timeout_seconds:
      typeof gitConfig.sync_timeout_seconds === "number" &&
      gitConfig.sync_timeout_seconds >= 5
        ? gitConfig.sync_timeout_seconds
        : DEFAULT_GIT_SETTINGS.sync_timeout_seconds,
    skip_hidden: gitConfig.skip_hidden ?? true,
    include_patterns:
      gitConfig.include_patterns && gitConfig.include_patterns.length > 0
        ? gitConfig.include_patterns
        : undefined,
    exclude_patterns:
      gitConfig.exclude_patterns && gitConfig.exclude_patterns.length > 0
        ? gitConfig.exclude_patterns
        : undefined,
  };
}

function gitBackedFileActionError(mode: KnowledgeAccessMode): string {
  return `Git-backed knowledge bases sync from the repository. Update the repository and ${mode === "files" ? "sync" : "reindex"} instead.`;
}

function saveFailureMessage(result: SaveConfigResult): string {
  return result.status === "error"
    ? result.message
    : "Save was superseded by newer draft edits";
}

function parsePatternsFromTextarea(value: string): string[] | undefined {
  const patterns = value
    .split("\n")
    .map((line) => line.trim())
    .filter(Boolean);
  return patterns.length > 0 ? patterns : undefined;
}

function formatPatternsForTextarea(patterns?: string[]): string {
  return patterns?.join("\n") ?? "";
}

function validateBaseName(baseName: string): string | null {
  if (!baseName.trim()) {
    return "Base name is required";
  }
  if (!/^[a-zA-Z0-9_-]+$/.test(baseName)) {
    return "Base name can only contain letters, numbers, underscores, and hyphens";
  }
  return null;
}

async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  if (!response.ok) {
    throw new Error(
      await apiErrorMessageFromResponse(
        response,
        response.statusText || `Request failed (${response.status})`,
      ),
    );
  }
  return response.json() as Promise<T>;
}

/** KnowledgeBaseConfig keys this editor renders by hand; More settings shows the rest. */
const KNOWLEDGE_BASE_EDITOR_FIELDS = [
  "mode",
  "description",
  "path",
  "watch",
  "chunk_size",
  "chunk_overlap",
  "git",
] as const;

/** The file table only lists rows, so it needs no optional table features. */
const fileTableFeatures = tableFeatures({});
type FileColumn = ColumnDef<typeof fileTableFeatures, KnowledgeFile>;

export function Knowledge() {
  const {
    config,
    updateKnowledgeBase,
    updateConfigValue,
    deleteKnowledgeBase,
    saveConfig,
    isDirty,
  } = useConfigStore();
  const { toast } = useToast();

  const [selectedBase, setSelectedBase] = useState<string>("");
  const [newBase, setNewBase] = useState<NewBaseForm>(EMPTY_NEW_BASE);
  useUnsavedDraft(JSON.stringify(newBase) !== JSON.stringify(EMPTY_NEW_BASE));
  const [snapshot, setSnapshot] = useState<KnowledgeSnapshot | null>(null);
  const activeSnapshot = snapshot?.baseId === selectedBase ? snapshot : null;
  const status = activeSnapshot?.status;
  const [gitRepoUrlReplacement, setGitRepoUrlReplacement] = useState("");
  const [loading, setLoading] = useState(true);
  const [uploading, setUploading] = useState(false);
  const [reindexing, setReindexing] = useState(false);
  const [savingSettings, setSavingSettings] = useState(false);
  const [creatingBase, setCreatingBase] = useState(false);
  const [deletingBase, setDeletingBase] = useState<string | null>(null);
  const [deletingFiles, setDeletingFiles] = useState<
    { baseId: string; path: string }[]
  >([]);
  const [dragActive, setDragActive] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const loadRequestIdRef = useRef(0);
  const selectedBaseRef = useRef("");

  const selectBase = useCallback((baseId: string) => {
    if (selectedBaseRef.current !== baseId) {
      selectedBaseRef.current = baseId;
      setSelectedBase(baseId);
      setGitRepoUrlReplacement("");
      setError(null);
    }
  }, []);

  const reportFailure = useCallback(
    (baseId: string, title: string, message: string) => {
      if (selectedBaseRef.current === baseId) {
        setError(message);
      }
      toast({ title, description: message, variant: "destructive" });
    },
    [toast],
  );

  const knowledgeBases = useMemo(
    () => config?.knowledge_bases ?? {},
    [config?.knowledge_bases],
  );
  const selectedBaseConfig = selectedBase
    ? knowledgeBases[selectedBase]
    : undefined;
  const settings = useMemo<KnowledgeBaseConfig>(
    () =>
      selectedBaseConfig
        ? {
            description: selectedBaseConfig.description ?? "",
            mode: selectedBaseConfig.mode ?? "semantic",
            path: selectedBaseConfig.path,
            watch: selectedBaseConfig.watch,
            ...normalizeChunking(
              selectedBaseConfig.chunk_size,
              selectedBaseConfig.chunk_overlap,
            ),
            git: selectedBaseConfig.git
              ? defaultGitSettings(selectedBaseConfig.git)
              : undefined,
          }
        : DEFAULT_BASE_SETTINGS,
    [selectedBaseConfig],
  );
  const settingsSourceType: KnowledgeSourceType = settings.git
    ? "git"
    : "local";
  const settingsMode: KnowledgeAccessMode = settings.mode ?? "semantic";
  const baseNames = useMemo(
    () => Object.keys(knowledgeBases).sort(),
    [knowledgeBases],
  );

  useEffect(() => {
    // The config draft changes before a create or delete commits on the server.
    if (selectedBase === deletingBase || (!selectedBase && creatingBase)) {
      return;
    }
    if (!baseNames.includes(selectedBase)) {
      selectBase(baseNames.length === 1 ? baseNames[0] : "");
    }
  }, [baseNames, creatingBase, deletingBase, selectBase, selectedBase]);

  const loadData = useCallback(async (baseId: string) => {
    if (selectedBaseRef.current !== baseId) {
      return;
    }
    const requestId = ++loadRequestIdRef.current;
    const isCurrentRequest = () =>
      selectedBaseRef.current === baseId &&
      loadRequestIdRef.current === requestId;

    setLoading(true);
    setError(null);

    try {
      if (!baseId) {
        setSnapshot(null);
        return;
      }

      const [statusData, filesData] = await Promise.all([
        fetchJson<KnowledgeStatus>(API_ENDPOINTS.knowledge.status(baseId)),
        fetchJson<KnowledgeFilesResponse>(
          API_ENDPOINTS.knowledge.files(baseId),
        ),
      ]);

      if (!isCurrentRequest()) {
        return;
      }

      if (statusData.base_id !== baseId || filesData.base_id !== baseId) {
        throw new Error(
          "Loaded knowledge data did not match the selected base",
        );
      }

      setSnapshot({
        baseId,
        status: {
          ...statusData,
          file_listing_degraded: filesData.file_listing_degraded,
          file_listing_error: filesData.file_listing_error ?? null,
        },
        files: filesData.files,
        totalSize: filesData.total_size,
      });
    } catch (err) {
      if (!isCurrentRequest()) {
        return;
      }
      setSnapshot(null);
      const message =
        err instanceof Error ? err.message : "Failed to load knowledge data";
      setError(message);
    } finally {
      if (isCurrentRequest()) {
        setLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadData(selectedBase);
  }, [selectedBase, loadData]);

  const updateSettings = useCallback(
    (updates: Partial<KnowledgeBaseConfig>) => {
      if (!selectedBase) {
        return;
      }

      const next = { ...settings, ...updates };
      // The draft holds the chunking the fields show, so any save sends a valid pair.
      updateKnowledgeBase(selectedBase, {
        ...next,
        ...normalizeChunking(next.chunk_size, next.chunk_overlap),
      });
    },
    [selectedBase, settings, updateKnowledgeBase],
  );

  const hasGitRepoUrlReplacement =
    settingsSourceType === "git" && gitRepoUrlReplacement.trim().length > 0;
  const canSaveSettings = isDirty || hasGitRepoUrlReplacement;

  useEffect(() => {
    setGitRepoUrlReplacement("");
  }, [settingsSourceType]);

  const updateGitSettings = useCallback(
    (updates: Partial<KnowledgeGitConfig>) => {
      if (!settings.git) {
        return;
      }
      updateSettings({
        git: {
          ...settings.git,
          ...updates,
        },
      });
    },
    [settings.git, updateSettings],
  );

  const updateNewBase = useCallback((updates: Partial<NewBaseForm>) => {
    setNewBase((previous) => ({ ...previous, ...updates }));
  }, []);

  const updateNewBaseGitSettings = useCallback(
    (updates: Partial<KnowledgeGitConfig>) => {
      setNewBase((previous) => ({
        ...previous,
        git: { ...previous.git, ...updates },
      }));
    },
    [],
  );

  const handleSaveSettings = useCallback(async () => {
    if (!selectedBase) {
      return;
    }

    const repoUrlReplacement = gitRepoUrlReplacement.trim();
    const gitSettings = settings.git
      ? {
          ...settings.git,
          repo_url: repoUrlReplacement || settings.git.repo_url,
        }
      : undefined;

    if (gitSettings && !gitSettings.repo_url.trim()) {
      setError("Repository URL is required when Git source is enabled");
      return;
    }
    if (
      gitSettings &&
      gitSettings.repo_url.includes(REDACTED_CREDENTIALS_SENTINEL)
    ) {
      setError("Repository URL contains a redacted credential placeholder");
      return;
    }

    if (settingsMode === "files" && !settings.path.trim()) {
      setError("Folder path is required for files-only knowledge bases");
      return;
    }

    const baseSettings: KnowledgeBaseConfig =
      settingsMode === "semantic" ? settings : { ...settings, watch: false };
    const nextSettings: KnowledgeBaseConfig = gitSettings
      ? {
          ...baseSettings,
          git: normalizeGitConfig(gitSettings),
        }
      : baseSettings;

    updateKnowledgeBase(selectedBase, nextSettings);

    setSavingSettings(true);
    setError(null);
    try {
      const result = await saveConfig();
      if (result.status !== "saved") {
        reportFailure(selectedBase, "Save failed", saveFailureMessage(result));
        return;
      }
      await loadData(selectedBase);
      if (selectedBaseRef.current === selectedBase) {
        setGitRepoUrlReplacement((current) =>
          current === gitRepoUrlReplacement ? "" : current,
        );
      }
      toast({
        title: "Knowledge settings saved",
        description: "Configuration has been updated.",
      });
    } catch (err) {
      reportFailure(
        selectedBase,
        "Save failed",
        err instanceof Error
          ? err.message
          : "Failed to save knowledge settings",
      );
    } finally {
      setSavingSettings(false);
    }
  }, [
    loadData,
    reportFailure,
    saveConfig,
    selectedBase,
    settings,
    settingsMode,
    gitRepoUrlReplacement,
    toast,
    updateKnowledgeBase,
  ]);

  const handleCreateBase = useCallback(async () => {
    const baseName = newBase.name.trim();
    const validationError = validateBaseName(baseName);
    if (validationError) {
      setError(validationError);
      return;
    }

    if (baseNames.includes(baseName)) {
      setError(`Knowledge base '${baseName}' already exists`);
      return;
    }

    setCreatingBase(true);
    setError(null);

    try {
      if (newBase.sourceType === "git" && !newBase.git.repo_url.trim()) {
        setError("Repository URL is required for Git-based knowledge bases");
        return;
      }

      const basePath =
        newBase.mode === "files"
          ? newBase.path.trim()
          : defaultPathForBase(baseName);
      if (!basePath) {
        setError("Folder path is required for files-only knowledge bases");
        return;
      }

      const nextBaseConfig: KnowledgeBaseConfig = {
        description: newBase.description.trim(),
        mode: newBase.mode,
        path: basePath,
        watch: newBase.mode === "semantic",
        chunk_size: DEFAULT_CHUNK_SIZE,
        chunk_overlap: DEFAULT_CHUNK_OVERLAP,
      };

      if (newBase.sourceType === "git") {
        nextBaseConfig.git = normalizeGitConfig(newBase.git);
      }

      updateKnowledgeBase(baseName, nextBaseConfig);
      const result = await saveConfig();
      if (result.status !== "saved") {
        reportFailure(
          selectedBase,
          "Create failed",
          saveFailureMessage(result),
        );
        return;
      }
      if (selectedBaseRef.current === selectedBase) {
        selectBase(baseName);
      } else if (selectedBaseRef.current === baseName) {
        // The user selected the new card while its config was still saving.
        void loadData(baseName);
      }
      setNewBase((current) => (current === newBase ? EMPTY_NEW_BASE : current));
      toast({
        title: "Knowledge base created",
        description:
          newBase.sourceType === "git"
            ? `Git base '${baseName}' is ready to sync.`
            : newBase.mode === "files"
              ? `Base '${baseName}' is ready for direct file access.`
              : `Base '${baseName}' is ready for uploads.`,
      });
    } catch (err) {
      reportFailure(
        selectedBase,
        "Create failed",
        err instanceof Error ? err.message : "Failed to create knowledge base",
      );
    } finally {
      setCreatingBase(false);
    }
  }, [
    baseNames,
    loadData,
    newBase,
    reportFailure,
    saveConfig,
    selectBase,
    selectedBase,
    toast,
    updateKnowledgeBase,
  ]);

  const handleDeleteBase = useCallback(async () => {
    if (!selectedBase) {
      return;
    }

    if (!window.confirm(`Delete knowledge base '${selectedBase}'?`)) {
      return;
    }

    const nextBase = baseNames.find((name) => name !== selectedBase) ?? "";

    setDeletingBase(selectedBase);
    setError(null);

    try {
      deleteKnowledgeBase(selectedBase);
      const result = await saveConfig();
      if (result.status !== "saved") {
        reportFailure(
          selectedBase,
          "Delete failed",
          saveFailureMessage(result),
        );
        return;
      }
      if (selectedBaseRef.current === selectedBase) {
        selectBase(nextBase);
      }
      toast({
        title: "Knowledge base deleted",
        description: `Deleted '${selectedBase}'.`,
      });
    } catch (err) {
      reportFailure(
        selectedBase,
        "Delete failed",
        err instanceof Error ? err.message : "Failed to delete knowledge base",
      );
    } finally {
      setDeletingBase(null);
    }
  }, [
    baseNames,
    deleteKnowledgeBase,
    reportFailure,
    saveConfig,
    selectBase,
    selectedBase,
    toast,
  ]);

  const uploadFiles = useCallback(
    async (selectedFiles: File[]) => {
      if (selectedFiles.length === 0 || !selectedBase) {
        return;
      }
      if (isDirty) {
        setDragActive(false);
        return;
      }
      if (settingsSourceType === "git") {
        setError(gitBackedFileActionError(settingsMode));
        return;
      }

      const formData = new FormData();
      selectedFiles.forEach((file) => {
        formData.append("files", file);
      });

      setUploading(true);
      setError(null);

      try {
        await fetchJson<{ uploaded: string[] }>(
          API_ENDPOINTS.knowledge.upload(selectedBase),
          {
            method: "POST",
            body: formData,
          },
        );
        await loadData(selectedBase);
        toast({
          title: "Upload complete",
          description: `Uploaded ${selectedFiles.length} file${
            selectedFiles.length === 1 ? "" : "s"
          } to '${selectedBase}'.`,
        });
      } catch (err) {
        reportFailure(
          selectedBase,
          "Upload failed",
          err instanceof Error ? err.message : "Failed to upload files",
        );
      } finally {
        setUploading(false);
      }
    },
    [
      isDirty,
      loadData,
      selectedBase,
      reportFailure,
      settingsSourceType,
      settingsMode,
      toast,
    ],
  );

  const handleDeleteFile = useCallback(
    async (baseId: string, path: string) => {
      if (selectedBaseRef.current !== baseId) {
        return;
      }
      if (settingsSourceType === "git") {
        setError(gitBackedFileActionError(settingsMode));
        return;
      }

      if (
        !window.confirm(`Delete '${path}' from knowledge base '${baseId}'?`)
      ) {
        return;
      }

      const deletion = { baseId, path };
      setDeletingFiles((pending) => [...pending, deletion]);
      setError(null);

      try {
        await fetchJson<{ success: boolean }>(
          API_ENDPOINTS.knowledge.deleteFile(baseId, path),
          {
            method: "DELETE",
          },
        );
        await loadData(baseId);
      } catch (err) {
        reportFailure(
          baseId,
          "Delete failed",
          err instanceof Error ? err.message : "Failed to delete file",
        );
      } finally {
        setDeletingFiles((pending) =>
          pending.filter((file) => file !== deletion),
        );
      }
    },
    [loadData, reportFailure, settingsMode, settingsSourceType],
  );

  const handleReindex = useCallback(async () => {
    if (!selectedBase) {
      return;
    }

    const actionName = settingsMode === "files" ? "Sync" : "Reindex";
    setReindexing(true);
    setError(null);

    try {
      await fetchJson<{ indexed_count: number }>(
        API_ENDPOINTS.knowledge.reindex(selectedBase),
        {
          method: "POST",
        },
      );
      await loadData(selectedBase);
      toast({
        title: `${actionName} complete`,
        description:
          settingsMode === "files"
            ? `Knowledge base '${selectedBase}' synced successfully.`
            : `Knowledge base '${selectedBase}' rebuilt successfully.`,
      });
    } catch (err) {
      reportFailure(
        selectedBase,
        `${actionName} failed`,
        err instanceof Error
          ? err.message
          : settingsMode === "files"
            ? "Failed to sync knowledge files"
            : "Failed to reindex knowledge files",
      );
    } finally {
      setReindexing(false);
    }
  }, [loadData, reportFailure, selectedBase, settingsMode, toast]);

  const columns: FileColumn[] = useMemo(() => {
    const baseColumns: FileColumn[] = [
      {
        accessorKey: "name",
        header: () => <span className="font-medium">Name</span>,
        cell: ({ row }) => (
          <div className="space-y-1">
            <div className="font-medium">{row.original.name}</div>
            <code className="text-xs text-muted-foreground">
              {row.original.path}
            </code>
          </div>
        ),
      },
      {
        accessorKey: "size",
        header: () => <span className="font-medium">Size</span>,
        cell: ({ row }) => formatBytes(row.original.size),
      },
      {
        accessorKey: "type",
        header: () => <span className="font-medium">Type</span>,
        cell: ({ row }) => <Badge variant="outline">{row.original.type}</Badge>,
      },
      {
        accessorKey: "modified",
        header: () => <span className="font-medium">Modified</span>,
        cell: ({ row }) => formatModifiedDate(row.original.modified),
      },
    ];

    if (!activeSnapshot || settingsSourceType === "git") {
      return baseColumns;
    }
    const { baseId } = activeSnapshot;

    return [
      ...baseColumns,
      {
        id: "actions",
        header: () => <span className="font-medium">Actions</span>,
        cell: ({ row }) => (
          <div className="flex justify-end">
            <Button
              variant="ghost"
              size="icon"
              onClick={() => handleDeleteFile(baseId, row.original.path)}
              disabled={
                isDirty ||
                deletingFiles.some(
                  (file) =>
                    file.baseId === baseId && file.path === row.original.path,
                )
              }
              title="Delete file"
              aria-label={`Delete ${row.original.path}`}
            >
              <Trash2 className="h-4 w-4 text-destructive" />
            </Button>
          </div>
        ),
      },
    ];
  }, [
    activeSnapshot,
    deletingFiles,
    handleDeleteFile,
    isDirty,
    settingsSourceType,
  ]);

  const table = useTable({
    features: fileTableFeatures,
    data: activeSnapshot?.files ?? EMPTY_FILES,
    columns,
  });

  const onFileInputChange = (event: ChangeEvent<HTMLInputElement>) => {
    const selectedFiles = event.target.files
      ? Array.from(event.target.files)
      : [];
    void uploadFiles(selectedFiles);
    event.target.value = "";
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragActive(false);
    if (isDirty) {
      return;
    }
    const droppedFiles = Array.from(event.dataTransfer.files || []);
    void uploadFiles(droppedFiles);
  };

  const createBaseNamePreview = newBase.name.trim() || "new_base_name";
  const createBasePathPreview = defaultPathForBase(createBaseNamePreview);
  const createFileModePathPlaceholder = fileModePathPlaceholder(
    createBaseNamePreview,
  );

  if (loading) {
    return (
      <div className="space-y-4">
        <div className="h-24 rounded-lg bg-muted animate-pulse" />
        <div className="h-96 rounded-lg bg-muted animate-pulse" />
      </div>
    );
  }

  return (
    <div className="h-full overflow-y-auto overflow-x-hidden">
      <div className="h-full flex flex-col gap-4">
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-xl">Knowledge Bases</CardTitle>
            <CardDescription>
              Manage separate knowledge bases and assign agents to a specific
              base.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap items-center gap-2">
              <Badge variant="outline">
                Configured Bases: {baseNames.length}
              </Badge>
              {selectedBase && (
                <Badge variant="default">Active: {selectedBase}</Badge>
              )}
            </div>

            <div className="space-y-3">
              {baseNames.length > 0 ? (
                <>
                  <p className="text-sm text-muted-foreground">
                    Select a base to manage. Settings and files below always
                    belong to the active base.
                  </p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-2">
                    {baseNames.map((baseName) => {
                      const baseConfig = knowledgeBases[baseName];
                      const isActive = baseName === selectedBase;
                      const baseSourceType = sourceTypeForBase(baseConfig);
                      const baseMode = baseConfig?.mode ?? "semantic";
                      return (
                        <button
                          key={baseName}
                          type="button"
                          onClick={() => selectBase(baseName)}
                          className={cn(
                            "rounded-md border p-3 text-left transition-colors",
                            isActive
                              ? "border-primary bg-primary/5"
                              : "border-border hover:bg-secondary",
                          )}
                          aria-pressed={isActive}
                        >
                          <div className="flex items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="font-medium">{baseName}</span>
                              {baseSourceType === "git" ? (
                                <Badge variant="secondary" className="gap-1">
                                  <GitBranch className="h-3 w-3" />
                                  Git
                                </Badge>
                              ) : (
                                <Badge variant="outline">Local</Badge>
                              )}
                              <Badge
                                variant={
                                  baseMode === "files" ? "secondary" : "outline"
                                }
                              >
                                {baseMode === "files" ? "Files" : "Semantic"}
                              </Badge>
                            </div>
                            {isActive && (
                              <Badge variant="default">Active</Badge>
                            )}
                          </div>
                          {baseSourceType === "git" ? (
                            <>
                              <p className="mt-1 truncate text-xs font-mono text-muted-foreground">
                                {baseConfig?.git?.repo_url
                                  ? redactUrlCredentials(
                                      baseConfig.git.repo_url,
                                    )
                                  : "Repository URL not configured"}
                              </p>
                              <p className="mt-1 text-xs text-muted-foreground">
                                Branch: {baseConfig?.git?.branch || "main"}
                              </p>
                            </>
                          ) : (
                            <>
                              <p className="mt-1 truncate text-xs font-mono text-muted-foreground">
                                {baseConfig?.path ??
                                  defaultPathForBase(baseName)}
                              </p>
                              <p className="mt-1 text-xs text-muted-foreground">
                                {baseMode === "files"
                                  ? "Agentic file access"
                                  : baseConfig?.watch
                                    ? "Advisory refresh on access"
                                    : "External edits need reindex"}
                              </p>
                            </>
                          )}
                        </button>
                      );
                    })}
                  </div>
                </>
              ) : (
                <p className="text-sm text-muted-foreground">
                  No knowledge bases configured yet. Add one below to start.
                </p>
              )}

              <Button
                variant="outline"
                onClick={handleDeleteBase}
                disabled={!selectedBase || deletingBase !== null || isDirty}
                className="w-full sm:w-auto"
              >
                <Trash2 className="h-4 w-4 mr-2" />
                {deletingBase ? "Deleting..." : "Delete Active Base"}
              </Button>
            </div>

            <div className="space-y-4 rounded-md border p-4">
              <div className="space-y-1">
                <p className="text-sm font-medium">Create Knowledge Base</p>
                <p className="text-xs text-muted-foreground">
                  Choose a source type first. Git bases can be configured in one
                  step.
                </p>
              </div>

              <div className="space-y-2">
                <label className="text-sm font-medium" htmlFor="new-base-name">
                  Base Name
                </label>
                <Input
                  id="new-base-name"
                  value={newBase.name}
                  onChange={(event) =>
                    updateNewBase({ name: event.target.value })
                  }
                  placeholder="new_base_name"
                />
              </div>

              <div className="space-y-2">
                <label
                  className="text-sm font-medium"
                  htmlFor="new-base-description"
                >
                  Description
                </label>
                <Textarea
                  id="new-base-description"
                  value={newBase.description}
                  onChange={(event) =>
                    updateNewBase({ description: event.target.value })
                  }
                  placeholder="Product docs, support notes, and operating procedures"
                  rows={3}
                />
              </div>

              <div className="space-y-2">
                <p className="text-sm font-medium">Source Type</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <Button
                    type="button"
                    variant={
                      newBase.sourceType === "local" ? "default" : "outline"
                    }
                    aria-label="Create local source"
                    onClick={() => updateNewBase({ sourceType: "local" })}
                    disabled={creatingBase || isDirty}
                    className="justify-start"
                  >
                    <FolderOpen className="h-4 w-4 mr-2" />
                    Local Folder
                  </Button>
                  <Button
                    type="button"
                    variant={
                      newBase.sourceType === "git" ? "default" : "outline"
                    }
                    aria-label="Create git source"
                    onClick={() => updateNewBase({ sourceType: "git" })}
                    disabled={creatingBase || isDirty}
                    className="justify-start"
                  >
                    <GitBranch className="h-4 w-4 mr-2" />
                    Git Repository
                  </Button>
                </div>
              </div>

              <div className="space-y-2">
                <p className="text-sm font-medium">Access Mode</p>
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                  <Button
                    type="button"
                    variant={
                      newBase.mode === "semantic" ? "default" : "outline"
                    }
                    aria-label="Create semantic search access"
                    onClick={() => updateNewBase({ mode: "semantic" })}
                    disabled={creatingBase || isDirty}
                    className="justify-start"
                  >
                    <Search className="h-4 w-4 mr-2" />
                    Semantic Search
                  </Button>
                  <Button
                    type="button"
                    variant={newBase.mode === "files" ? "default" : "outline"}
                    aria-label="Create files-only access"
                    onClick={() => updateNewBase({ mode: "files" })}
                    disabled={creatingBase || isDirty}
                    className="justify-start"
                  >
                    <FolderOpen className="h-4 w-4 mr-2" />
                    Files Only
                  </Button>
                </div>
              </div>

              {newBase.mode === "files" ? (
                <div className="space-y-2">
                  <label
                    className="text-sm font-medium"
                    htmlFor="new-base-path"
                  >
                    Folder Path
                  </label>
                  <Input
                    id="new-base-path"
                    value={newBase.path}
                    onChange={(event) =>
                      updateNewBase({ path: event.target.value })
                    }
                    placeholder={createFileModePathPlaceholder}
                  />
                  <p className="text-xs text-muted-foreground">
                    Use an assigned agent workspace path so file-aware tools can
                    inspect this source.
                  </p>
                </div>
              ) : null}

              {newBase.sourceType === "git" ? (
                <div className="space-y-3 rounded-md border p-3">
                  <div className="space-y-2">
                    <label
                      className="text-sm font-medium"
                      htmlFor="new-base-git-repo-url"
                    >
                      Repository URL
                    </label>
                    <Input
                      id="new-base-git-repo-url"
                      value={newBase.git.repo_url}
                      onChange={(event) =>
                        updateNewBaseGitSettings({
                          repo_url: event.target.value,
                        })
                      }
                      placeholder="https://github.com/org/repo"
                    />
                  </div>
                  <div className="space-y-2">
                    <label
                      className="text-sm font-medium"
                      htmlFor="new-base-git-branch"
                    >
                      Branch
                    </label>
                    <ParsedInput
                      id="new-base-git-branch"
                      value={newBase.git.branch ?? "main"}
                      format={(branch) => branch}
                      parse={branchOrMain}
                      onChange={(branch) =>
                        updateNewBaseGitSettings({ branch })
                      }
                      placeholder="main"
                    />
                  </div>
                </div>
              ) : newBase.mode === "semantic" ? (
                <p className="text-xs text-muted-foreground">
                  Local base folder path: <code>{createBasePathPreview}</code>
                </p>
              ) : null}

              <div className="flex justify-end">
                <Button
                  variant="outline"
                  onClick={handleCreateBase}
                  disabled={creatingBase || isDirty}
                >
                  <Plus className="h-4 w-4 mr-2" />
                  {creatingBase
                    ? "Creating..."
                    : newBase.sourceType === "git"
                      ? "Create Git Base"
                      : "Add Base"}
                </Button>
              </div>
            </div>
          </CardContent>
        </Card>

        {selectedBase ? (
          <>
            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base">Base Settings</CardTitle>
                <CardDescription>
                  Configure source and sync behavior for{" "}
                  <code>{selectedBase}</code>.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="space-y-2">
                  <p className="text-sm font-medium">Source Type</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <Button
                      type="button"
                      variant={
                        settingsSourceType === "local" ? "default" : "outline"
                      }
                      aria-label="Settings local source"
                      onClick={() => updateSettings({ git: undefined })}
                      disabled={savingSettings}
                      className="justify-start"
                    >
                      <FolderOpen className="h-4 w-4 mr-2" />
                      Local Folder
                    </Button>
                    <Button
                      type="button"
                      variant={
                        settingsSourceType === "git" ? "default" : "outline"
                      }
                      aria-label="Settings git source"
                      onClick={() =>
                        updateSettings({
                          git: defaultGitSettings(settings.git),
                          poll_interval_seconds: undefined,
                        })
                      }
                      disabled={savingSettings}
                      className="justify-start"
                    >
                      <GitBranch className="h-4 w-4 mr-2" />
                      Git Repository
                    </Button>
                  </div>
                </div>

                <div className="space-y-2">
                  <p className="text-sm font-medium">Access Mode</p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                    <Button
                      type="button"
                      variant={
                        settingsMode === "semantic" ? "default" : "outline"
                      }
                      aria-label="Settings semantic search access"
                      onClick={() =>
                        updateSettings({
                          mode: "semantic",
                          path:
                            settings.path.trim() ||
                            defaultPathForBase(selectedBase),
                        })
                      }
                      disabled={savingSettings}
                      className="justify-start"
                    >
                      <Search className="h-4 w-4 mr-2" />
                      Semantic Search
                    </Button>
                    <Button
                      type="button"
                      variant={settingsMode === "files" ? "default" : "outline"}
                      aria-label="Settings files-only access"
                      onClick={() =>
                        updateSettings({
                          mode: "files",
                          path:
                            settings.path.trim() ===
                            defaultPathForBase(selectedBase)
                              ? ""
                              : settings.path,
                          watch: false,
                          poll_interval_seconds: undefined,
                        })
                      }
                      disabled={savingSettings}
                      className="justify-start"
                    >
                      <FolderOpen className="h-4 w-4 mr-2" />
                      Files Only
                    </Button>
                  </div>
                </div>

                <div className="space-y-2">
                  <label
                    className="text-sm font-medium"
                    htmlFor="knowledge-description"
                  >
                    Search Description
                  </label>
                  <Textarea
                    id="knowledge-description"
                    value={settings.description ?? ""}
                    onChange={(event) =>
                      updateSettings({ description: event.target.value })
                    }
                    placeholder="Product docs, support notes, and operating procedures"
                    rows={3}
                  />
                </div>

                <div className="space-y-2">
                  <label
                    className="text-sm font-medium"
                    htmlFor="knowledge-path"
                  >
                    Folder Path
                  </label>
                  <Input
                    id="knowledge-path"
                    value={settings.path}
                    onChange={(event) =>
                      updateSettings({ path: event.target.value })
                    }
                    placeholder={
                      settingsMode === "files"
                        ? fileModePathPlaceholder(selectedBase)
                        : defaultPathForBase(selectedBase)
                    }
                  />
                  {settingsMode === "files" ? (
                    <p className="text-xs text-muted-foreground">
                      Use an assigned agent workspace path so file-aware tools
                      can inspect this source.
                    </p>
                  ) : null}
                </div>

                {settingsSourceType === "local" &&
                settingsMode === "semantic" ? (
                  <div className="flex items-center justify-between rounded-md border p-3">
                    <div className="space-y-1">
                      <p className="text-sm font-medium">Refresh on Access</p>
                      <p className="text-xs text-muted-foreground">
                        Local folders only. Schedule a background refresh when
                        assigned agents access this base.
                      </p>
                    </div>
                    <Checkbox
                      checked={settings.watch}
                      onCheckedChange={(checked) =>
                        updateSettings({ watch: checked === true })
                      }
                    />
                  </div>
                ) : null}

                {settingsMode === "semantic" ? (
                  <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-chunk-size"
                      >
                        Chunk Size (characters)
                      </label>
                      <ParsedInput
                        id="knowledge-chunk-size"
                        type="number"
                        format={String}
                        min={MIN_CHUNK_SIZE}
                        value={settings.chunk_size ?? DEFAULT_CHUNK_SIZE}
                        parse={(text) => {
                          const parsedValue = Number.parseInt(text, 10);
                          return Number.isNaN(parsedValue) ||
                            parsedValue < MIN_CHUNK_SIZE
                            ? MIN_CHUNK_SIZE
                            : parsedValue;
                        }}
                        onChange={(chunk_size) =>
                          updateSettings({ chunk_size })
                        }
                      />
                      <p className="text-xs text-muted-foreground">
                        Larger chunks reduce requests but increase per-request
                        token load.
                      </p>
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-chunk-overlap"
                      >
                        Chunk Overlap (characters)
                      </label>
                      <ParsedInput
                        id="knowledge-chunk-overlap"
                        type="number"
                        format={String}
                        min={0}
                        value={settings.chunk_overlap ?? DEFAULT_CHUNK_OVERLAP}
                        parse={(text) => {
                          const parsedValue = Number.parseInt(text, 10);
                          const nextChunkSize =
                            settings.chunk_size ?? DEFAULT_CHUNK_SIZE;
                          return Number.isNaN(parsedValue)
                            ? 0
                            : Math.max(
                                0,
                                Math.min(parsedValue, nextChunkSize - 1),
                              );
                        }}
                        onChange={(chunk_overlap) =>
                          updateSettings({ chunk_overlap })
                        }
                      />
                      <p className="text-xs text-muted-foreground">
                        Must stay lower than chunk size.
                      </p>
                    </div>
                  </div>
                ) : null}

                {settingsSourceType === "git" && settings.git ? (
                  <div className="space-y-4 rounded-md border p-3">
                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-current-repo-url"
                      >
                        Current Repository URL
                      </label>
                      <Input
                        id="knowledge-git-current-repo-url"
                        value={redactUrlCredentials(settings.git.repo_url)}
                        readOnly
                        placeholder="https://github.com/org/repo"
                      />
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-replacement-repo-url"
                      >
                        Replacement Repository URL
                      </label>
                      <Input
                        id="knowledge-git-replacement-repo-url"
                        value={gitRepoUrlReplacement}
                        onChange={(event) =>
                          setGitRepoUrlReplacement(event.target.value)
                        }
                        placeholder="https://github.com/org/repo"
                      />
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-branch"
                      >
                        Branch
                      </label>
                      <ParsedInput
                        id="knowledge-git-branch"
                        value={settings.git.branch ?? "main"}
                        format={(branch) => branch}
                        parse={branchOrMain}
                        onChange={(branch) => updateGitSettings({ branch })}
                        placeholder="main"
                      />
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-poll-interval-seconds"
                      >
                        Poll Interval (seconds)
                      </label>
                      <ParsedInput
                        id="knowledge-git-poll-interval-seconds"
                        type="number"
                        min={5}
                        value={settings.git.poll_interval_seconds ?? 300}
                        format={String}
                        parse={secondsAtLeastFive}
                        onChange={(poll_interval_seconds) =>
                          updateGitSettings({ poll_interval_seconds })
                        }
                      />
                      <p className="text-xs text-muted-foreground">
                        Minimum snapshot age before checking for Git updates on
                        access.
                      </p>
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-credentials-service"
                      >
                        Credentials Service (optional)
                      </label>
                      <ParsedInput
                        id="knowledge-git-credentials-service"
                        value={settings.git.credentials_service}
                        format={(service) => service ?? ""}
                        parse={(text) => text.trim() || undefined}
                        onChange={(credentials_service) =>
                          updateGitSettings({ credentials_service })
                        }
                        placeholder="github-pat"
                      />
                      <p className="text-xs text-muted-foreground">
                        Service name in Credentials tab for private HTTPS repos.
                      </p>
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-sync-timeout-seconds"
                      >
                        Sync Timeout (seconds)
                      </label>
                      <ParsedInput
                        id="knowledge-git-sync-timeout-seconds"
                        type="number"
                        min={5}
                        value={settings.git.sync_timeout_seconds ?? 3600}
                        format={String}
                        parse={secondsAtLeastFive}
                        onChange={(sync_timeout_seconds) =>
                          updateGitSettings({ sync_timeout_seconds })
                        }
                      />
                      <p className="text-xs text-muted-foreground">
                        Abort a hung Git command after this many seconds.
                      </p>
                    </div>

                    <div className="flex items-center justify-between rounded-md border p-3">
                      <div className="space-y-1">
                        <p className="text-sm font-medium">Enable Git LFS</p>
                        <p className="text-xs text-muted-foreground">
                          Pull Git LFS objects after each sync for repositories
                          with large files.
                        </p>
                      </div>
                      <Checkbox
                        aria-label="Enable Git LFS"
                        checked={settings.git.lfs ?? false}
                        onCheckedChange={(checked) =>
                          updateGitSettings({ lfs: checked === true })
                        }
                      />
                    </div>

                    <div className="flex items-center justify-between rounded-md border p-3">
                      <div className="space-y-1">
                        <p className="text-sm font-medium">Skip Hidden Files</p>
                        <p className="text-xs text-muted-foreground">
                          Ignore dotfiles and hidden paths while indexing.
                        </p>
                      </div>
                      <Checkbox
                        aria-label="Skip Hidden Files"
                        checked={settings.git.skip_hidden ?? true}
                        onCheckedChange={(checked) =>
                          updateGitSettings({ skip_hidden: checked === true })
                        }
                      />
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-include-patterns"
                      >
                        Include Patterns (optional)
                      </label>
                      <ParsedTextarea
                        id="knowledge-git-include-patterns"
                        value={settings.git.include_patterns}
                        format={formatPatternsForTextarea}
                        parse={parsePatternsFromTextarea}
                        onChange={(include_patterns) =>
                          updateGitSettings({ include_patterns })
                        }
                        placeholder="docs/**"
                        className="min-h-[96px]"
                      />
                      <p className="text-xs text-muted-foreground">
                        Root-anchored glob patterns. Only matching files will be
                        indexed.
                      </p>
                    </div>

                    <div className="space-y-2">
                      <label
                        className="text-sm font-medium"
                        htmlFor="knowledge-git-exclude-patterns"
                      >
                        Exclude Patterns (optional)
                      </label>
                      <ParsedTextarea
                        id="knowledge-git-exclude-patterns"
                        value={settings.git.exclude_patterns}
                        format={formatPatternsForTextarea}
                        parse={parsePatternsFromTextarea}
                        onChange={(exclude_patterns) =>
                          updateGitSettings({ exclude_patterns })
                        }
                        placeholder="docs/private/**"
                        className="min-h-[96px]"
                      />
                      <p className="text-xs text-muted-foreground">
                        Root-anchored glob patterns to exclude after include
                        filtering.
                      </p>
                    </div>

                    <p className="text-xs text-muted-foreground">
                      File upload and delete actions are disabled for Git
                      sources. Update the repository and{" "}
                      {settingsMode === "files" ? "sync" : "reindex"} to refresh
                      content.
                    </p>
                  </div>
                ) : null}

                {selectedBaseConfig && (
                  <SchemaSection
                    title="More settings"
                    definition="KnowledgeBaseConfig"
                    value={selectedBaseConfig}
                    path={["knowledge_bases", selectedBase]}
                    exclude={KNOWLEDGE_BASE_EDITOR_FIELDS}
                    onFieldChange={(key, next) =>
                      updateConfigValue(
                        ["knowledge_bases", selectedBase, key],
                        next,
                      )
                    }
                  />
                )}

                <div className="flex justify-end">
                  <Button
                    variant="outline"
                    onClick={handleSaveSettings}
                    disabled={savingSettings || !canSaveSettings}
                  >
                    {savingSettings ? "Saving..." : "Save Settings"}
                  </Button>
                </div>
              </CardContent>
            </Card>

            <Card>
              <CardContent className="py-3">
                <div className="flex flex-wrap items-center gap-2">
                  <Badge variant="outline">
                    Files: {status?.file_count ?? 0}
                  </Badge>
                  <Badge
                    variant={
                      (status?.mode ?? settingsMode) === "files"
                        ? "secondary"
                        : "outline"
                    }
                  >
                    {(status?.mode ?? settingsMode) === "files"
                      ? "Files Only"
                      : "Semantic Search"}
                  </Badge>
                  {(status?.mode ?? settingsMode) === "semantic" ? (
                    <Badge variant="outline">
                      Indexed: {status?.indexed_count ?? 0}
                    </Badge>
                  ) : null}
                  <Badge variant="outline">
                    Total Size: {formatBytes(activeSnapshot?.totalSize ?? 0)}
                  </Badge>
                  {status?.refreshing ||
                  status?.refresh_state === "refreshing" ? (
                    <Badge variant="default">Refresh Running</Badge>
                  ) : null}
                  {status?.refresh_state === "stale" ? (
                    <Badge variant="secondary">Refresh Pending</Badge>
                  ) : null}
                  {status?.refresh_state === "refresh_failed" ||
                  status?.last_error ? (
                    <Badge variant="destructive">Refresh Failed</Badge>
                  ) : null}
                  {status?.file_listing_degraded ? (
                    <Badge variant="destructive">File Listing Degraded</Badge>
                  ) : null}
                  {status?.git ? (
                    <>
                      <Badge
                        variant={status.git.syncing ? "default" : "outline"}
                      >
                        {status.git.syncing ? "Refreshing" : "Idle"}
                      </Badge>
                      <Badge variant="outline">
                        {status.git.repo_present
                          ? "Repo Present"
                          : "Repo Missing"}
                      </Badge>
                      <Badge variant="outline">
                        {status.git.initial_sync_complete
                          ? "Snapshot Ready"
                          : "Snapshot Pending"}
                      </Badge>
                      {status.git.lfs ? (
                        <Badge variant="secondary">LFS</Badge>
                      ) : null}
                      {status.git.last_error ? (
                        <Badge variant="destructive">Git Error</Badge>
                      ) : null}
                    </>
                  ) : null}
                </div>
                <p className="text-sm text-muted-foreground mt-2">
                  Folder: <code>{status?.folder_path ?? "-"}</code>
                </p>
                {status?.last_error ? (
                  <p className="mt-2 text-sm text-destructive">
                    Refresh Error: {status.last_error}
                  </p>
                ) : null}
                {status?.file_listing_degraded ? (
                  <p className="mt-2 text-sm text-destructive">
                    File Listing:{" "}
                    {status.file_listing_error ??
                      "Knowledge file listing is incomplete."}
                  </p>
                ) : null}
                {status?.git ? (
                  <div className="mt-2 space-y-1 text-sm text-muted-foreground">
                    <p>
                      Repo:{" "}
                      <code>{redactUrlCredentials(status.git.repo_url)}</code> (
                      {status.git.branch})
                    </p>
                    {status.git.last_successful_commit ? (
                      <p>
                        Last Commit:{" "}
                        <code>{status.git.last_successful_commit}</code>
                      </p>
                    ) : null}
                    {status.git.last_successful_sync_at ? (
                      <p>
                        Last Sync:{" "}
                        {formatModifiedDate(status.git.last_successful_sync_at)}
                      </p>
                    ) : null}
                    {status.git.last_error ? (
                      <p>Git Error: {status.git.last_error}</p>
                    ) : null}
                  </div>
                ) : null}
              </CardContent>
            </Card>
          </>
        ) : null}

        {isDirty && (
          <Card className="border-amber-500/30">
            <CardContent className="py-3 text-sm text-amber-700 dark:text-amber-300">
              Save settings before uploading, deleting, or reindexing files.
            </CardContent>
          </Card>
        )}

        {error && (
          <Card className="border-destructive/30">
            <CardContent className="py-3 text-sm text-destructive">
              {error}
            </CardContent>
          </Card>
        )}

        {selectedBase && (
          <>
            {settingsSourceType === "git" ? (
              <Card>
                <CardContent className="py-6">
                  <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                    <div>
                      <p className="font-medium">Repository-managed files</p>
                      <p className="text-sm text-muted-foreground">
                        Update the configured repository, then{" "}
                        {settingsMode === "files" ? "sync" : "reindex"} to
                        refresh this base.
                      </p>
                    </div>
                    <Button
                      variant="outline"
                      onClick={handleReindex}
                      disabled={reindexing || isDirty}
                    >
                      <RefreshCw
                        className={cn(
                          "h-4 w-4 mr-2",
                          reindexing && "animate-spin",
                        )}
                      />
                      {reindexing
                        ? settingsMode === "files"
                          ? "Syncing..."
                          : "Reindexing..."
                        : settingsMode === "files"
                          ? "Sync"
                          : "Reindex"}
                    </Button>
                  </div>
                </CardContent>
              </Card>
            ) : (
              <Card
                className={cn(
                  "border-dashed transition-colors",
                  dragActive && !isDirty
                    ? "border-primary bg-primary/5"
                    : "border-border",
                )}
                onDragOver={(event) => {
                  event.preventDefault();
                  if (isDirty) {
                    setDragActive(false);
                    return;
                  }
                  setDragActive(true);
                }}
                onDragLeave={(event) => {
                  event.preventDefault();
                  setDragActive(false);
                }}
                onDrop={onDrop}
              >
                <CardContent className="py-6">
                  <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                    <div>
                      <p className="font-medium">
                        Drop files here or upload manually
                      </p>
                      <p className="text-sm text-muted-foreground">
                        {settingsMode === "files"
                          ? "Agents can inspect these files from their workspace knowledge path."
                          : "Supported formats are auto-detected by agno readers."}
                      </p>
                    </div>
                    <div className="flex gap-2">
                      <input
                        ref={fileInputRef}
                        type="file"
                        className="hidden"
                        multiple
                        onChange={onFileInputChange}
                      />
                      <Button
                        variant="outline"
                        onClick={() => fileInputRef.current?.click()}
                        disabled={uploading || isDirty}
                      >
                        <Upload className="h-4 w-4 mr-2" />
                        {uploading ? "Uploading..." : "Upload"}
                      </Button>
                      {settingsMode === "semantic" ? (
                        <Button
                          variant="outline"
                          onClick={handleReindex}
                          disabled={reindexing || isDirty}
                        >
                          <RefreshCw
                            className={cn(
                              "h-4 w-4 mr-2",
                              reindexing && "animate-spin",
                            )}
                          />
                          {reindexing ? "Reindexing..." : "Reindex"}
                        </Button>
                      ) : null}
                    </div>
                  </div>
                </CardContent>
              </Card>
            )}

            <Card>
              <CardHeader className="pb-3">
                <CardTitle className="text-base">Knowledge Files</CardTitle>
              </CardHeader>
              <CardContent>
                <div className="max-h-[55vh] overflow-auto rounded-md border">
                  <table className="w-full min-w-[760px] text-sm">
                    <thead>
                      {table.getHeaderGroups().map((headerGroup) => (
                        <tr
                          key={headerGroup.id}
                          className="border-b bg-muted/50"
                        >
                          {headerGroup.headers.map((header) => (
                            <th
                              key={header.id}
                              className="px-4 py-2.5 text-left align-middle"
                            >
                              {header.isPlaceholder
                                ? null
                                : flexRender(
                                    header.column.columnDef.header,
                                    header.getContext(),
                                  )}
                            </th>
                          ))}
                        </tr>
                      ))}
                    </thead>
                    <tbody>
                      {table.getRowModel().rows.length === 0 ? (
                        <tr>
                          <td
                            colSpan={columns.length}
                            className="px-4 py-8 text-center text-muted-foreground"
                          >
                            {settingsSourceType === "git"
                              ? "No repository files available yet."
                              : "No files uploaded yet."}
                          </td>
                        </tr>
                      ) : (
                        table.getRowModel().rows.map((row) => (
                          <tr key={row.id} className="border-b last:border-b-0">
                            {row.getAllCells().map((cell) => (
                              <td
                                key={cell.id}
                                className="px-4 py-2.5 align-middle"
                              >
                                {flexRender(
                                  cell.column.columnDef.cell,
                                  cell.getContext(),
                                )}
                              </td>
                            ))}
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </CardContent>
            </Card>
          </>
        )}
        {!selectedBase && baseNames.length > 0 && (
          <Card>
            <CardContent className="py-4 text-sm text-muted-foreground">
              Select a knowledge base to view and manage files.
            </CardContent>
          </Card>
        )}
      </div>
    </div>
  );
}
