import { checkpointSupport } from "./cacheCheckpoints.js";
import type { ProviderCapabilities } from "../interface.js";

export function validateContextWindowTokens(
  value: unknown,
  label: string,
): number {
  if (!Number.isInteger(value) || (value as number) <= 0) {
    throw new Error(`${label} must be a positive integer`);
  }

  return value as number;
}

export function createProviderCapabilities(
  contextWindowTokens: number,
): ProviderCapabilities {
  return {
    contextWindowTokens: validateContextWindowTokens(
      contextWindowTokens,
      "contextWindowTokens",
    ),
  };
}

/** Transport evidence is separate from model eligibility; unknown models remain usable. */
export function describeModelCapabilities(
  provider: string,
  model: string,
): import("../interface.js").ModelCapabilities {
  const transport = providerTransports[provider] ?? "chat_completions";
  const known =
    provider === "anthropic" && /^claude-(sonnet|opus|haiku)-4/.test(model);
  const checkpoint = checkpointSupport(provider, model);
  return {
    model,
    transport,
    toolCalling: known ? "supported" : "unknown",
    parallelToolCalls: known ? "supported" : "unknown",
    exposedReasoning: known ? "supported" : "unknown",
    structuredOutput: "unknown",
    promptCaching: {
      support: checkpoint ? "supported" : "unknown",
      mechanisms:
        checkpoint === "nova"
          ? ["implicit", "checkpoint"]
          : checkpoint
            ? ["checkpoint"]
            : [],
      controls: checkpoint ? ["cacheCheckpoint"] : [],
      readTokens: checkpoint
        ? "supported"
        : provider === "ollama"
          ? "unsupported"
          : "unknown",
      writeTokens: checkpoint
        ? "supported"
        : provider === "ollama"
          ? "unsupported"
          : "unknown",
    },
    usage: "supported",
    requestControls: {
      toolChoice:
        provider === "ollama" || provider === "openai-chatgpt"
          ? "unsupported"
          : "supported",
      outputTokenLimit:
        provider === "openai-chatgpt" ? "unsupported" : "supported",
    },
  };
}

const providerTransports: Record<string, string> = {
  anthropic: "messages",
  bedrock: "converse_stream",
  ollama: "ollama_chat",
  "openai-chatgpt": "chatgpt_responses",
  openai: "responses",
  meta: "responses",
  xai: "chat_completions_or_responses",
};

export function withModelCapabilities(
  capabilities: ProviderCapabilities,
  provider: string,
  model: string,
): ProviderCapabilities {
  return {
    ...capabilities,
    features: describeModelCapabilities(provider, model),
  };
}
