import { responsesCacheSupport } from "./responsesCaching.js";
import { checkpointSupport } from "./cacheCheckpoints.js";
import type { ModelCapabilities, ProviderCapabilities } from "../interface.js";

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
    promptCaching: describePromptCaching(provider, checkpoint, model),
    usage: "supported",
    requestControls: describeRequestControls(provider),
  };
}

function describePromptCaching(
  provider: string,
  checkpoint: ReturnType<typeof checkpointSupport>,
  model: string,
): ModelCapabilities["promptCaching"] {
  const routed = describeRoutedCaching(provider, model, checkpoint);
  if (routed) return routed;
  const responses = responsesCacheSupport(provider, model);
  if (responses.automatic || provider === "openai-chatgpt")
    return describeResponsesCaching(responses);
  return describeCheckpointCaching(provider, checkpoint);
}

function describeResponsesCaching(
  responses: ReturnType<typeof responsesCacheSupport>,
): ModelCapabilities["promptCaching"] {
  return {
    support: responses.automatic ? "supported" : "unknown",
    mechanisms: responses.explicit ? ["implicit", "checkpoint"] : ["implicit"],
    controls: responses.automatic
      ? [
          "promptCacheKey",
          ...(responses.explicit
            ? ["promptCacheOptions"]
            : ["promptCacheRetention"]),
          ...(responses.explicit ? ["cacheCheckpoint"] : []),
        ]
      : [],
    readTokens: "supported",
    writeTokens: responses.explicit ? "supported" : "unknown",
  };
}

function describeCheckpointCaching(
  provider: string,
  checkpoint: ReturnType<typeof checkpointSupport>,
): ModelCapabilities["promptCaching"] {
  const counters = checkpoint ? "supported" : "unknown";
  return {
    support: checkpoint ? "supported" : "unknown",
    mechanisms:
      checkpoint === "nova"
        ? ["implicit", "checkpoint"]
        : checkpoint
          ? ["checkpoint"]
          : [],
    controls: checkpoint ? ["cacheCheckpoint"] : [],
    readTokens: counters,
    writeTokens: counters,
  };
}

function describeRequestControls(
  provider: string,
): ModelCapabilities["requestControls"] {
  return {
    toolChoice:
      provider === "ollama" || provider === "openai-chatgpt"
        ? "unsupported"
        : "supported",
    outputTokenLimit:
      provider === "openai-chatgpt" ? "unsupported" : "supported",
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

function describeRoutedCaching(
  provider: string,
  model: string,
  checkpoint: ReturnType<typeof checkpointSupport>,
): ModelCapabilities["promptCaching"] | undefined {
  const controls: Record<string, string[]> = {
    gemini: ["cachedContent"],
    openrouter: ["sessionId"],
    xai: ["conversationId"],
    cloudflare: ["sessionAffinity"],
  };
  if (!controls[provider]) return undefined;
  const eligible = routedCacheEligible(provider, model);
  return {
    support: eligible || checkpoint ? "supported" : "unknown",
    mechanisms: routedCacheMechanisms(provider, eligible, checkpoint),
    controls: [
      ...controls[provider]!.filter(
        (field) => field !== "cachedContent" || eligible,
      ),
      ...(checkpoint ? ["cacheCheckpoint"] : []),
    ],
    readTokens: "supported",
    writeTokens: provider === "openrouter" ? "supported" : "unknown",
  };
}

function routedCacheMechanisms(
  provider: string,
  eligible: boolean,
  checkpoint: ReturnType<typeof checkpointSupport>,
): ModelCapabilities["promptCaching"]["mechanisms"] {
  return [
    ...(eligible ? ["implicit"] : []),
    ...(provider === "gemini" && eligible ? ["reference"] : []),
    ...(checkpoint ? ["checkpoint"] : []),
  ];
}

function routedCacheEligible(provider: string, model: string): boolean {
  switch (provider) {
    case "gemini":
      return geminiCacheEligible(model);
    case "xai":
      return /^grok-/.test(model);
    case "openrouter":
      return routedOpenAiCacheEligible(model);
    case "cloudflare":
      return /^(?:@cf|cf)\/(?:meta\/llama-3\.3-70b-instruct-fp8-fast|moonshotai\/kimi-k2\.6|deepseek-ai\/deepseek-v4\.1-flash-1017)$/.test(
        model,
      );
    default:
      return false;
  }
}

function routedOpenAiCacheEligible(model: string): boolean {
  return (
    model.startsWith("openai/") &&
    responsesCacheSupport("openai", model.slice(7)).automatic
  );
}

export function geminiCacheEligible(model: string): boolean {
  return /^gemini-(?:2\.5|3)[.-]/.test(model);
}
