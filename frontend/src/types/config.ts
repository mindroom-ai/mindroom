import type { PROVIDERS } from "@/lib/providers";
import { toolNames, type ToolEntry } from "@/lib/toolEntry";

export type ProviderType = keyof typeof PROVIDERS;
export type MemoryBackend = "mem0" | "file" | "none" | `plugin:${string}`;
export type MemorySearchMode = "keyword" | "semantic";
export type WorkerScope = "shared" | "user" | "user_agent";
export type PrivateWorkerScope = Exclude<WorkerScope, "shared">;
export type AgentPolicySource =
  "private.per" | "agent.worker_scope" | "defaults.worker_scope" | "unscoped";
export type AgentPoliciesByAgent = Record<string, AgentPolicy>;
const DEFAULT_PRIVATE_KNOWLEDGE_PATH = "memory";
export const SHARED_CONTEXT_FILE_PLACEHOLDER = "SOUL.md";

export interface ModelPricing {
  input?: number; // USD per million uncached input tokens (required by the backend)
  output?: number; // USD per million output tokens (required by the backend)
  cache_read?: number | null; // Defaults to the input price
  cache_write?: number | null; // Defaults to the input price
  tiers?: ModelPricingTier[];
}

export interface ModelPricingTier extends Omit<ModelPricing, "tiers"> {
  above_input_tokens: number;
  input: number;
  output: number;
}

export interface BudgetsConfig {
  monthly_limit_usd?: number | null; // Default cap per user; unset leaves users uncapped
  fallback_model: string;
}

export type ReasoningLevel =
  "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max";

export interface ModelConfig {
  provider: ProviderType;
  id: string;
  tags?: string[];
  display_name?: string | null;
  icon?: string | null;
  api?: "responses" | "chat_completions" | null;
  context_window?: number | null;
  stream_idle_timeout_seconds?: number | null;
  host?: string; // For ollama
  api_key?: string | null; // Model-specific key from config.yaml
  extra_kwargs?: Record<string, unknown>; // Additional provider-specific parameters
  pricing?: ModelPricing | null; // Used to measure spend against budgets
  reasoning?: { levels: ReasoningLevel[]; default: ReasoningLevel } | null; // `name@level` picks a level
  fallbacks?: string[]; // Other model names to answer with when this model's provider cannot serve
}

export interface MemoryConfig {
  backend?: MemoryBackend;
  embedder: {
    provider: string;
    tags?: string[];
    config: {
      model: string;
      credentials_service?: string;
      host?: string;
      dimensions?: number;
    };
  };
  search?: {
    mode?: MemorySearchMode;
    include?: string[];
    include_entrypoint?: boolean;
  };
  auto_flush?: {
    enabled?: boolean;
    flush_interval_seconds?: number;
    idle_seconds?: number;
    stale_ttl_seconds?: number;
    retry_cooldown_seconds?: number;
    max_retry_cooldown_seconds?: number;
    batch?: {
      max_sessions_per_cycle?: number;
      max_sessions_per_agent_per_cycle?: number;
    };
    extractor?: {
      no_reply_token?: string;
      max_messages_per_flush?: number;
      max_chars_per_flush?: number;
      max_extraction_seconds?: number;
      include_memory_context?: {
        memory_snippets?: number;
        snippet_max_chars?: number;
      };
    };
  };
}

export interface KnowledgeGitConfig {
  repo_url: string;
  branch?: string;
  poll_interval_seconds?: number;
  credentials_service?: string;
  lfs?: boolean;
  sync_timeout_seconds?: number;
  skip_hidden?: boolean;
  include_patterns?: string[];
  exclude_patterns?: string[];
}

export interface KnowledgeBaseConfig {
  mode?: "semantic" | "files";
  description?: string;
  path: string;
  watch: boolean;
  chunk_size?: number;
  chunk_overlap?: number;
  poll_interval_seconds?: number;
  git?: KnowledgeGitConfig;
}

export interface AgentPrivateKnowledgeConfig {
  enabled?: boolean;
  description?: string;
  path?: string | null;
  watch?: boolean;
  chunk_size?: number;
  chunk_overlap?: number;
  git?: KnowledgeGitConfig | null;
}

export interface AgentPrivateConfig {
  per: PrivateWorkerScope;
  root?: string | null;
  template_dir?: string | null;
  context_files?: string[] | null;
  knowledge?: AgentPrivateKnowledgeConfig | null;
}

export type ThreadMode = "thread" | "room";

export interface ResponderAccessConfig {
  current_room_members?: boolean;
  members_of_rooms?: string[];
  users?: string[];
}

export interface CompactionConfig {
  enabled?: boolean;
  threshold_tokens?: number | null;
  threshold_percent?: number | null;
  replay_window_tokens?: number | null;
  reserve_tokens?: number;
  timeout_seconds?: number | null;
  model?: string | null;
  fallback_model?: string | null;
}

const DEFAULT_INHERITED_TOOLS = ["scheduler"] as const;

// Authored required-compaction fields except model names, which have their own
// clear semantics. Like the backend, ignore idle settings when determining
// whether required compaction is enabled.
const COMPACTION_NON_MODEL_FIELDS: readonly (keyof CompactionConfig)[] = [
  "enabled",
  "threshold_tokens",
  "threshold_percent",
  "replay_window_tokens",
  "reserve_tokens",
  "timeout_seconds",
];

function hasAuthoredNonModelCompactionField(
  compaction: CompactionConfig,
): boolean {
  return COMPACTION_NON_MODEL_FIELDS.some(
    (field) => compaction[field] !== undefined,
  );
}

function isPureCompactionModelClear(compaction: CompactionConfig): boolean {
  const modelFields = [compaction.model, compaction.fallback_model];
  return (
    modelFields.some((value) => value === null) &&
    modelFields.every((value) => value === null || value === undefined) &&
    !hasAuthoredNonModelCompactionField(compaction)
  );
}

function isEmptyCompactionOverride(compaction: CompactionConfig): boolean {
  return (
    compaction.model === undefined &&
    compaction.fallback_model === undefined &&
    !hasAuthoredNonModelCompactionField(compaction)
  );
}

function resolveAuthoredCompactionEnabled(
  compaction: CompactionConfig | null | undefined,
): boolean {
  if (compaction === null) {
    return false;
  }
  if (compaction === undefined) {
    return true;
  }
  if (compaction.enabled !== undefined) {
    return compaction.enabled;
  }
  return true;
}

export function resolveEffectiveCompactionEnabled(
  compaction: CompactionConfig | null | undefined,
  defaultCompaction: CompactionConfig | null | undefined,
): boolean {
  const defaultEnabled = resolveAuthoredCompactionEnabled(defaultCompaction);
  if (compaction == null) {
    return defaultEnabled;
  }
  if (compaction.enabled !== undefined) {
    return compaction.enabled;
  }
  if (
    isEmptyCompactionOverride(compaction) ||
    isPureCompactionModelClear(compaction)
  ) {
    return defaultEnabled;
  }
  return true;
}

export function resolveEffectiveDefaultTools(
  defaults: Config["defaults"] | null | undefined,
): string[] {
  const defaultTools = defaults?.tools;
  if (defaultTools !== undefined) {
    return toolNames(defaultTools);
  }
  return [...DEFAULT_INHERITED_TOOLS];
}

/** The agent's own tool names, then the inherited defaults it does not opt out of. */
export function resolveEffectiveAgentTools(
  agent: Pick<Agent, "tools" | "include_default_tools">,
  defaults: Config["defaults"] | null | undefined,
): string[] {
  return [
    ...new Set([
      ...toolNames(agent.tools),
      ...(agent.include_default_tools === false
        ? []
        : resolveEffectiveDefaultTools(defaults)),
    ]),
  ];
}

export interface Agent {
  id: string; // The key in the agents object
  display_name: string;
  role: string;
  tools: ToolEntry[];
  include_default_tools?: boolean; // Whether to merge defaults.tools into this agent's tools
  skills: string[];
  instructions: string[];
  rooms: string[];
  access?: ResponderAccessConfig;
  credential_managers?: string[];
  knowledge_bases?: string[];
  context_files?: string[]; // Workspace-relative files loaded into each freshly built agent instance
  markdown?: boolean; // Per-agent markdown override
  memory_backend?: MemoryBackend; // Per-agent memory backend override (inherits memory.backend when omitted)
  compaction?: CompactionConfig | null; // Per-agent required-compaction overrides
  model?: string; // Reference to a model in the models section
  show_tool_calls?: boolean; // Show tool call details inline in responses (defaults to true)
  worker_tools?: string[]; // Tool names to route through scoped workers (overrides defaults)
  worker_scope?: WorkerScope | null;
  private?: AgentPrivateConfig | null;
  delegate_to?: string[]; // Agent names this agent can delegate tasks to
  thread_mode?: ThreadMode; // Conversation threading mode
  room_thread_modes?: Record<string, ThreadMode>; // Room-specific thread mode overrides
  num_history_runs?: number | null; // Number of prior runs to include as history
  num_history_messages?: number | null; // Max messages from history (mutually exclusive with num_history_runs)
  max_tool_calls_from_history?: number | null; // Max tool call messages replayed from history
  max_tool_calls_per_turn?: number | null; // Max tool calls one turn may execute
  allow_ai_tags?: string[] | "any" | null; // Optional further restriction on AI destinations
  allow_self_config?: boolean; // Allow agent to modify its own configuration via a tool
}

export interface Team {
  id: string; // The key in the teams object
  display_name: string;
  role: string;
  agents: string[]; // List of agent IDs
  rooms: string[];
  access?: ResponderAccessConfig;
  mode: "coordinate" | "collaborate";
  model?: string; // Optional team-specific model
  compaction?: CompactionConfig | null; // Per-team required-compaction overrides
  num_history_runs?: number | null; // Number of prior scoped runs to include as team history
  num_history_messages?: number | null; // Max team-scoped history messages (mutually exclusive with num_history_runs)
  max_tool_calls_from_history?: number | null; // Max tool call messages replayed from team history
  max_tool_calls_per_turn?: number | null; // Max tool calls one turn may execute
}

// Authored agents and teams may omit these fields; the store fills them in on load.
type AgentDefaultedField = "tools" | "skills" | "instructions" | "rooms";
type TeamDefaultedField = "rooms" | "mode";

export type AgentConfig = Omit<Agent, "id" | AgentDefaultedField> &
  Partial<Pick<Agent, AgentDefaultedField>>;

export type TeamConfig = Omit<Team, "id" | TeamDefaultedField> &
  Partial<Pick<Team, TeamDefaultedField>>;

export interface Room {
  id: string; // Room identifier
  display_name: string;
  description?: string;
  agents: string[]; // List of agent IDs in this room
  model?: string; // Room-specific model override
}

export interface RoomConfig {
  display_name?: string;
  description?: string;
  join_policy?: "invite" | "knock" | "public";
  listed?: boolean;
  encrypted?: boolean;
  invite_users?: string[];
  admins?: string[];
  reply_mode?: "auto" | "mentions";
}

export interface RoomDefaultsConfig {
  join_policy?: "invite" | "knock" | "public";
  listed?: boolean;
  encrypted?: boolean;
  invite_users?: string[];
  admins?: string[];
}

export interface VoiceSTTConfig {
  provider: "openai" | "openai_compatible";
  model: string;
  tags?: string[];
  api_key?: string;
  host?: string;
  extra_kwargs?: Record<string, unknown>;
}

export interface VoiceLLMConfig {
  model: string;
}

export interface VoiceConfig {
  enabled: boolean;
  dictation?: boolean | null;
  visible_router_echo: boolean;
  stt: VoiceSTTConfig;
  intelligence: VoiceLLMConfig;
}

export interface Config {
  administrators?: string[];
  authorization?: { aliases?: Record<string, string[]> }; // Bridge aliases per canonical Matrix user
  budgets?: BudgetsConfig | null;
  memory: MemoryConfig;
  knowledge_bases?: Record<string, KnowledgeBaseConfig>;
  models: Record<string, ModelConfig>;
  judgments?: Record<string, unknown>;
  agents: Record<string, AgentConfig>;
  defaults?: {
    markdown: boolean;
    compaction?: CompactionConfig;
    show_tool_calls?: boolean;
    worker_scope?: WorkerScope | null;
    worker_tools?: string[]; // Tool names to route through scoped workers by default for all agents
    tools?: ToolEntry[];
    enable_streaming?: boolean;
    large_message_strategy?: "sidecar" | "split"; // Oversized message delivery strategy (defaults to sidecar)
    show_stop_button?: boolean;
    num_history_runs?: number | null;
    num_history_messages?: number | null;
    max_tool_calls_from_history?: number | null;
    max_tool_calls_per_turn?: number; // Default per-turn tool-call budget (1000)
    allow_self_config?: boolean;
  };
  router: {
    model: string;
    access?: ResponderAccessConfig;
  };
  rooms?: Record<string, RoomConfig>; // Managed Matrix room metadata
  room_defaults?: RoomDefaultsConfig; // Defaults for managed Matrix rooms
  room_models?: Record<string, string>; // Room-specific model overrides for teams
  teams?: Record<string, TeamConfig>; // Teams configuration
  personal_agents?: Record<string, unknown>; // Templates that give each onboarded user their own agent
  voice?: VoiceConfig; // Voice configuration
}

export interface AgentPolicy {
  agent_name: string;
  is_private: boolean;
  effective_execution_scope: WorkerScope | null;
  scope_label: string;
  scope_source: AgentPolicySource;
  dashboard_credentials_supported: boolean;
  team_eligibility_reason: string | null;
  private_knowledge_base_id: string | null;
  private_workspace_enabled: boolean;
  private_agent_knowledge_enabled: boolean;
}

/** The path enabled private knowledge stores for an authored path. */
export function enabledPrivateKnowledgePath(
  path: string | null | undefined,
): string {
  return path?.trim() || DEFAULT_PRIVATE_KNOWLEDGE_PATH;
}

function normalizePrivateKnowledgeConfig(
  knowledge: AgentPrivateKnowledgeConfig | null | undefined,
): AgentPrivateKnowledgeConfig | null | undefined {
  if (knowledge == null) {
    return knowledge;
  }

  if (knowledge.enabled === true) {
    return {
      ...knowledge,
      path: enabledPrivateKnowledgePath(knowledge.path),
    };
  }

  const trimmedPath = knowledge.path?.trim();
  return {
    ...knowledge,
    path: trimmedPath || undefined,
  };
}

function normalizePrivateConfig(
  privateConfig: AgentPrivateConfig | null | undefined,
): AgentPrivateConfig | null | undefined {
  if (privateConfig == null) {
    return privateConfig;
  }

  return {
    ...privateConfig,
    per: privateConfig.per ?? "user",
    knowledge: normalizePrivateKnowledgeConfig(privateConfig.knowledge),
  };
}

function normalizeCompactionConfig(
  compaction: CompactionConfig | null | undefined,
): CompactionConfig | null | undefined {
  if (compaction == null) {
    return compaction;
  }

  const normalizeModelName = (
    modelName: string | null | undefined,
  ): string | null | undefined =>
    modelName === null
      ? null
      : modelName?.trim()
        ? modelName.trim()
        : undefined;
  const hasExplicitNullClear = Object.values(compaction).some(
    (value) => value === null,
  );
  const normalizedCompaction: CompactionConfig = {
    ...compaction,
    model: normalizeModelName(compaction.model),
    fallback_model: normalizeModelName(compaction.fallback_model),
  };

  if (
    Object.values(normalizedCompaction).every((value) => value == null) &&
    !hasExplicitNullClear
  ) {
    return undefined;
  }

  if (
    normalizedCompaction.enabled === undefined &&
    !isEmptyCompactionOverride(normalizedCompaction) &&
    !isPureCompactionModelClear(normalizedCompaction)
  ) {
    normalizedCompaction.enabled = true;
  }

  return normalizedCompaction;
}

function normalizeCompactionUpdates<
  T extends { compaction?: CompactionConfig | null },
>(entity: T, updates: Partial<T>): Partial<T> {
  const normalizedUpdates: Partial<T> = { ...updates };
  const nextCompaction =
    "compaction" in updates ? updates.compaction : entity.compaction;

  if ("compaction" in updates || nextCompaction != null) {
    normalizedUpdates.compaction = normalizeCompactionConfig(
      nextCompaction,
    ) as Partial<T>["compaction"];
  }

  return normalizedUpdates;
}

export function getDefaultPrivateConfig(
  agent: Pick<Agent, "private">,
): AgentPrivateConfig {
  if (agent.private != null) {
    return agent.private;
  }
  return {
    per: "user",
  };
}

export function normalizeAgentUpdates(
  agent: Agent,
  updates: Partial<Agent>,
): Partial<Agent> {
  const normalizedUpdates = normalizeCompactionUpdates(agent, updates);
  const nextPrivate = "private" in updates ? updates.private : agent.private;

  if (nextPrivate != null) {
    normalizedUpdates.private = normalizePrivateConfig(nextPrivate);
    normalizedUpdates.worker_scope = undefined;
  }

  return normalizedUpdates;
}

export function normalizeTeamUpdates(
  team: Team,
  updates: Partial<Team>,
): Partial<Team> {
  return normalizeCompactionUpdates(team, updates);
}
