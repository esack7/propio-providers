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
  const transport =
    provider === "anthropic"
      ? "messages"
      : provider === "bedrock"
        ? "converse_stream"
        : provider === "ollama"
          ? "ollama_chat"
          : provider === "openai-chatgpt"
            ? "chatgpt_responses"
            : provider === "openai" || provider === "meta"
              ? "responses"
              : provider === "xai"
                ? "chat_completions_or_responses"
                : "chat_completions";
  const known =
    provider === "anthropic" && /^claude-(sonnet|opus|haiku)-4/.test(model);
  return {
    model,
    transport,
    toolCalling: known ? "supported" : "unknown",
    parallelToolCalls: known ? "supported" : "unknown",
    exposedReasoning: known ? "supported" : "unknown",
    structuredOutput: "unknown",
    promptCaching: {
      support: "unknown",
      mechanisms: [],
      controls: [],
      readTokens: provider === "ollama" ? "unsupported" : "unknown",
      writeTokens: provider === "ollama" ? "unsupported" : "unknown",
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
