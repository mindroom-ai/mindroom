import type { ReactElement } from "react";
import Anthropic from "@lobehub/icons/es/Anthropic/components/Mono";
import Cerebras from "@lobehub/icons/es/Cerebras/components/Mono";
import DeepSeek from "@lobehub/icons/es/DeepSeek/components/Mono";
import Google from "@lobehub/icons/es/Google/components/Mono";
import Groq from "@lobehub/icons/es/Groq/components/Mono";
import Ollama from "@lobehub/icons/es/Ollama/components/Mono";
import OpenAI from "@lobehub/icons/es/OpenAI/components/Mono";
import OpenRouter from "@lobehub/icons/es/OpenRouter/components/Mono";
import ZAI from "@lobehub/icons/es/ZAI/components/Mono";
import { Brain, ShieldCheck } from "lucide-react";

export interface ProviderInfo {
  id: string;
  name: string;
  description?: string;
  color: string;
  icon: (className?: string) => ReactElement;
  requiresApiKey: boolean;
}

export const PROVIDERS: Record<string, ProviderInfo> = {
  openai: {
    id: "openai",
    name: "OpenAI",
    description: "Configure your OpenAI API key for GPT models",
    color:
      "bg-green-500/10 text-green-600 dark:text-green-400 border-green-500/20",
    icon: (className = "h-5 w-5") => <OpenAI className={className} />,
    requiresApiKey: true,
  },
  anthropic: {
    id: "anthropic",
    name: "Anthropic",
    description: "Configure your Anthropic API key for Claude models",
    color:
      "bg-purple-500/10 text-purple-600 dark:text-purple-400 border-purple-500/20",
    icon: (className = "h-5 w-5") => <Anthropic className={className} />,
    requiresApiKey: true,
  },
  ollama: {
    id: "ollama",
    name: "Ollama",
    description: "Local Ollama server",
    color:
      "bg-orange-500/10 text-orange-600 dark:text-orange-400 border-orange-500/20",
    icon: (className = "h-5 w-5") => <Ollama className={className} />,
    requiresApiKey: false,
  },
  openrouter: {
    id: "openrouter",
    name: "OpenRouter",
    description: "Configure your OpenRouter API key",
    color: "bg-blue-500/10 text-blue-600 dark:text-blue-400 border-blue-500/20",
    icon: (className = "h-5 w-5") => <OpenRouter className={className} />,
    requiresApiKey: true,
  },
  trustedrouter: {
    id: "trustedrouter",
    name: "TrustedRouter",
    description: "Configure your TrustedRouter API key",
    color: "bg-teal-500/10 text-teal-600 dark:text-teal-400 border-teal-500/20",
    icon: (className = "h-5 w-5") => <ShieldCheck className={className} />,
    requiresApiKey: true,
  },
  gemini: {
    id: "gemini",
    name: "Google Gemini",
    description: "Configure your Google API key for Gemini models",
    color: "bg-cyan-500/10 text-cyan-600 dark:text-cyan-400 border-cyan-500/20",
    icon: (className = "h-5 w-5") => <Google className={className} />,
    requiresApiKey: true,
  },
  google: {
    id: "google",
    name: "Google Gemini",
    description: "Configure your Google API key for Gemini models",
    color: "bg-cyan-500/10 text-cyan-600 dark:text-cyan-400 border-cyan-500/20",
    icon: (className = "h-5 w-5") => <Google className={className} />,
    requiresApiKey: true,
  },
  vertexai_claude: {
    id: "vertexai_claude",
    name: "Vertex AI Claude",
    description: "Run Anthropic Claude models through Google Vertex AI",
    color: "bg-sky-500/10 text-sky-600 dark:text-sky-400 border-sky-500/20",
    icon: (className = "h-5 w-5") => <Google className={className} />,
    requiresApiKey: false,
  },
  groq: {
    id: "groq",
    name: "Groq",
    description: "Configure your Groq API key for fast inference",
    color:
      "bg-yellow-500/10 text-yellow-600 dark:text-yellow-400 border-yellow-500/20",
    icon: (className = "h-5 w-5") => <Groq className={className} />,
    requiresApiKey: true,
  },
  deepseek: {
    id: "deepseek",
    name: "DeepSeek",
    description: "Configure your DeepSeek API key",
    color:
      "bg-indigo-500/10 text-indigo-600 dark:text-indigo-400 border-indigo-500/20",
    icon: (className = "h-5 w-5") => <DeepSeek className={className} />,
    requiresApiKey: true,
  },
  cerebras: {
    id: "cerebras",
    name: "Cerebras",
    description: "Configure your Cerebras API key for fast inference",
    color:
      "bg-amber-500/10 text-amber-600 dark:text-amber-400 border-amber-500/20",
    icon: (className = "h-5 w-5") => <Cerebras className={className} />,
    requiresApiKey: true,
  },
  zai: {
    id: "zai",
    name: "Z.ai",
    description: "Configure your Z.ai API key for GLM models",
    color:
      "bg-slate-500/10 text-slate-600 dark:text-slate-400 border-slate-500/20",
    icon: (className = "h-5 w-5") => <ZAI className={className} />,
    requiresApiKey: true,
  },
};

// Providers the picker does not list and that do not require an API key.
const UNLISTED_KEYLESS_PROVIDER_IDS = new Set([
  "codex",
  "openai_codex",
  "kimi",
  "kimi_code",
  "bedrock_claude",
  "claude_code",
  "github_copilot",
  "copilot",
  "synthetic",
]);

export function isGitHubCopilotProvider(providerId: string): boolean {
  const id = providerId.trim().toLowerCase().replace(/-/g, "_");
  return id === "github_copilot" || id === "copilot";
}

// Helper function to get provider info with fallback
export function getProviderInfo(providerId: string): ProviderInfo {
  return (
    PROVIDERS[providerId] || {
      id: providerId,
      name: providerId,
      color: "bg-gray-500/10 text-gray-600 dark:text-gray-400",
      icon: (className = "h-5 w-5") => <Brain className={className} />,
      requiresApiKey:
        !UNLISTED_KEYLESS_PROVIDER_IDS.has(providerId) &&
        !isGitHubCopilotProvider(providerId),
    }
  );
}

// Get list of providers for dropdowns ('google' is listed as its alias 'gemini')
export function getProviderList(): ProviderInfo[] {
  return Object.values(PROVIDERS).filter(
    (provider) => provider.id !== "google",
  );
}
