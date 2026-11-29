import { ChatRequest, ChatStreamEvent } from "./types.js";

/**
 * Provider capability information for the currently configured model.
 */
export type CapabilitySupport = "supported" | "unsupported" | "unknown";

export interface ModelCapabilities {
  readonly model: string;
  readonly transport: string;
  readonly toolCalling: CapabilitySupport;
  readonly parallelToolCalls: CapabilitySupport;
  readonly exposedReasoning: CapabilitySupport;
  readonly structuredOutput: CapabilitySupport;
  readonly promptCaching: {
    readonly support: CapabilitySupport;
    readonly mechanisms: readonly string[];
    readonly controls: readonly string[];
    readonly readTokens: CapabilitySupport;
    readonly writeTokens: CapabilitySupport;
  };
  readonly usage: CapabilitySupport;
  readonly requestControls: {
    readonly toolChoice: CapabilitySupport;
    readonly outputTokenLimit: CapabilitySupport;
  };
}

export interface ProviderCapabilities {
  /** Missing/unknown features require ordinary prompts and no optional controls. */
  readonly features?: ModelCapabilities;
  readonly contextWindowTokens: number;
  /** False means images must be rejected before submission. Undefined preserves legacy behavior. */
  readonly supportsImages?: boolean;
  /**
   * Whether the provider accepts synthetic (caller-fabricated) assistant
   * tool-call history that was never produced by the model. Providers that
   * verify tool-call provenance (e.g. Gemini's thought signatures) reject
   * such history; callers should inline that content into a user message
   * instead. undefined/true = supported.
   */
  readonly supportsSyntheticToolCallHistory?: boolean;
}

/**
 * LLMProvider interface defining the contract for all LLM provider implementations
 */
export interface LLMProvider {
  /**
   * Provider identifier
   */
  readonly name: string;

  /**
   * Return capability info for the active model. Implementations may use
   * internal lookup tables; callers can override via per-model config.
   */
  getCapabilities(model?: string): ProviderCapabilities;

  /**
   * Streaming chat completion
   * @param request - The chat request with messages, model, and optional tools
   * @returns AsyncIterable yielding ChatStreamEvent objects for assistant text/tool calls/status updates
   */
  streamChat(request: ChatRequest): AsyncIterable<ChatStreamEvent>;
}
