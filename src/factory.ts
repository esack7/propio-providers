import {
  validateModelCapabilities,
  validateOpenAiAuthConfig,
} from "./configValidation.js";
import { OpenAiSubscriptionProvider } from "./providers/openaiSubscription.js";

import { ProviderInvalidRequestError } from "./types.js";
import { LLMProvider } from "./interface.js";
import {
  ProviderConfig,
  OllamaProviderConfig,
  BedrockProviderConfig,
  OpenRouterProviderConfig,
  GeminiProviderConfig,
  XaiProviderConfig,
  CloudflareProviderConfig,
  AnthropicProviderConfig,
  OpenAiProviderConfig,
  MetaProviderConfig,
  Model,
} from "./config.js";
import type {
  ProviderDiagnosticListener,
  ProviderRetryConfig,
} from "./diagnostics.js";
import { OllamaProvider } from "./providers/ollama.js";
import { BedrockProvider } from "./providers/bedrock.js";
import { OpenRouterProvider } from "./providers/openrouter.js";
import { GeminiProvider } from "./providers/gemini.js";
import { XaiProvider } from "./providers/xai.js";
import { CloudflareProvider } from "./providers/cloudflare.js";
import { AnthropicProvider } from "./providers/anthropic.js";
import { OpenAiProvider } from "./providers/openai.js";
import { MetaProvider } from "./providers/meta.js";

/** Caller-owned, immutable registration binding; never serialized into config. */
export interface ProviderRuntimeOptions {
  readonly openAiCredentialSource?: (accountId: string) => {
    readonly getAccessToken: (signal?: AbortSignal) => Promise<string>;
  };
  /** Applies only to explicit ChatGPT plan providers; defaults to five minutes. */
  readonly openAiSubscription?: { readonly idleTimeoutMs?: number };
}

/**
 * Factory function to create LLM provider instances from configuration.
 *
 * This factory encapsulates provider instantiation logic, allowing new providers to be added
 * without modifying the Agent class. The factory uses a switch statement on type field
 * to determine which provider class to instantiate.
 *
 * @param config - Provider configuration containing type field and provider-specific settings
 * @param modelKey - Optional model key override. If provided, uses this instead of config.defaultModel
 * @returns An LLMProvider interface instance configured according to the provided config
 * @throws Error if the provider type is unknown or unsupported
 *
 * @example
 * // Create an Ollama provider
 * const ollamaProvider = createProvider({
 *   name: 'local-ollama',
 *   type: 'ollama',
 *   models: [{ name: 'Llama', key: 'llama3.2', contextWindowTokens: 8192 }],
 *   defaultModel: 'llama3.2',
 *   host: 'http://localhost:11434'
 * });
 *
 * @example
 * // Create a Bedrock provider with specific model
 * const bedrockProvider = createProvider({
 *   name: 'bedrock',
 *   type: 'bedrock',
 *   models: [{ name: 'Claude 3.5', key: 'anthropic.claude-3-5-sonnet-20241022-v2:0', contextWindowTokens: 200000 }],
 *   defaultModel: 'anthropic.claude-3-5-sonnet-20241022-v2:0',
 *   region: 'us-west-2'
 * }, 'anthropic.claude-3-5-sonnet-20241022-v2:0');
 */
function instantiateProvider(
  config: ProviderConfig,
  modelKey?: string,
  onDiagnosticEvent?: ProviderDiagnosticListener,
  debugLoggingEnabled = false,
  retryConfig?: ProviderRetryConfig,
  runtimeOptions?: ProviderRuntimeOptions,
): LLMProvider {
  const model = selectModel(config, modelKey);

  const resolveModelConfig = (): Model => {
    const modelConfig = config.models.find((entry) => entry.key === model);
    if (!modelConfig) {
      const availableModels = config.models
        .map((entry) => entry.key)
        .join(", ");
      throw new Error(
        `Model "${model}" not found in provider "${config.name}". Available: ${availableModels}`,
      );
    }
    return modelConfig;
  };

  // Switch statement pattern for mapping provider type to implementation.
  // Each case instantiates the appropriate provider class with extracted config.
  switch (config.type) {
    case "ollama": {
      const modelConfig = resolveModelConfig();
      return new OllamaProvider({
        model: model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        host: (config as OllamaProviderConfig).host,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    case "bedrock": {
      const modelConfig = resolveModelConfig();
      return new BedrockProvider({
        model: model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        region: (config as BedrockProviderConfig).region,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    case "openrouter": {
      const openRouterConfig = config as OpenRouterProviderConfig;
      const modelConfig = resolveModelConfig();
      return new OpenRouterProvider({
        model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        apiKey: openRouterConfig.apiKey,
        httpReferer: openRouterConfig.httpReferer,
        xTitle: openRouterConfig.xTitle,
        provider: openRouterConfig.provider,
        fallbackModels: openRouterConfig.fallbackModels,
        debugEchoUpstreamBody: openRouterConfig.debugEchoUpstreamBody,
        debugLoggingEnabled,
        onDiagnosticEvent,
        retryConfig,
      });
    }
    case "openai": {
      const openAiConfig = config as OpenAiProviderConfig;
      const modelConfig = resolveModelConfig();
      return createOpenAiProvider(
        openAiConfig,
        {
          model,
          contextWindowTokens: modelConfig.contextWindowTokens,
          apiKey: openAiConfig.apiKey,
          retryConfig,
          onDiagnosticEvent,
        },
        runtimeOptions,
      );
    }

    case "meta": {
      const metaConfig = config as MetaProviderConfig;
      const modelConfig = resolveModelConfig();
      return new MetaProvider({
        model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        apiKey: metaConfig.apiKey,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    default:
      return instantiateChatProvider(config, resolveModelConfig(), {
        model,
        retryConfig,
        onDiagnosticEvent,
      });
  }
}

export const providerTypes = [
  "ollama",
  "bedrock",
  "openrouter",
  "openai",
  "meta",
  "gemini",
  "xai",
  "cloudflare",
  "anthropic",
] as const;

/** Preserve the concrete adapter while applying exact-model capability declarations. */
export function createProvider(
  config: ProviderConfig,
  modelKey?: string,
  onDiagnosticEvent?: ProviderDiagnosticListener,
  debugLoggingEnabled = false,
  retryConfig?: ProviderRetryConfig,
  runtimeOptions?: ProviderRuntimeOptions,
): LLMProvider {
  if (!(providerTypes as readonly string[]).includes(config.type))
    throw new Error(
      `Unknown provider type: "${config.type}". Valid providers: ${providerTypes.join(", ")}`,
    );
  if (!Array.isArray(config.models))
    throw new Error("Provider models must be an array");
  for (const model of config.models)
    validateModelCapabilities(model.capabilities);
  const provider = instantiateProvider(
    config,
    modelKey,
    onDiagnosticEvent,
    debugLoggingEnabled,
    retryConfig,
    runtimeOptions,
  );
  const describe = provider.getCapabilities.bind(provider);
  const selectedModel = modelKey || config.defaultModel;
  // Snapshot declarations: later config mutation must not change a running provider.
  const declarations = new Map(
    config.models.map((model) => [model.key, { ...model.capabilities }]),
  );
  provider.getCapabilities = (requestedModel) => {
    const model = requestedModel || selectedModel;
    const capabilities = describe(model);
    return {
      ...capabilities,
      features: capabilities.features
        ? { ...capabilities.features, ...declarations.get(model) }
        : undefined,
    };
  };
  const streamChat = provider.streamChat.bind(provider);
  provider.streamChat = async function* (request) {
    const features = provider.getCapabilities(
      request.model || selectedModel,
    ).features;
    if (
      request.toolChoice !== undefined &&
      request.toolChoice !== "none" &&
      features?.toolCalling === "unsupported"
    )
      throw new ProviderInvalidRequestError(
        `Model ${request.model || selectedModel} does not support explicit toolChoice; omit it or select a tool-capable model`,
      );
    yield* streamChat(request);
  };
  return provider;
}

/**
 * Extract the default model name from a provider configuration.
 *
 * This utility function provides a centralized way to extract the default model name from any
 * provider configuration type. All provider configs now have a top-level defaultModel field.
 *
 * @param config - The provider configuration object
 * @returns The default model key string
 *
 * @example
 * const model = extractModelFromConfig({
 *   name: 'ollama',
 *   type: 'ollama',
 *   models: [{ name: 'Llama', key: 'llama3.2', contextWindowTokens: 8192 }],
 *   defaultModel: 'llama3.2'
 * });
 * console.log(model); // 'llama3.2'
 */
export function extractModelFromConfig(config: ProviderConfig): string {
  return config.defaultModel;
}

function createSubscriptionProvider(
  config: OpenAiProviderConfig,
  options: ConstructorParameters<typeof OpenAiProvider>[0],
  runtimeOptions?: ProviderRuntimeOptions,
): LLMProvider | undefined {
  validateOpenAiAuthConfig(config);
  if (config.auth?.mode !== "chatgpt") return undefined;
  const source = runtimeOptions?.openAiCredentialSource?.(
    config.auth.accountId,
  );
  if (!source)
    throw new Error(
      "ChatGPT access requires a caller-owned openAiCredentialSource for the selected account.",
    );
  return new OpenAiSubscriptionProvider({
    ...options,
    getAccessToken: source.getAccessToken,
    idleTimeoutMs: runtimeOptions?.openAiSubscription?.idleTimeoutMs,
  });
}

function selectModel(config: ProviderConfig, modelKey?: string): string {
  return modelKey || config.defaultModel;
}

function createOpenAiProvider(
  config: OpenAiProviderConfig,
  options: ConstructorParameters<typeof OpenAiProvider>[0],
  runtimeOptions?: ProviderRuntimeOptions,
): LLMProvider {
  return (
    createSubscriptionProvider(config, options, runtimeOptions) ??
    new OpenAiProvider(options)
  );
}

function instantiateChatProvider(
  config: ProviderConfig,
  modelConfig: Model,
  common: {
    model: string;
    retryConfig?: ProviderRetryConfig;
    onDiagnosticEvent?: ProviderDiagnosticListener;
  },
): LLMProvider {
  const { model, retryConfig, onDiagnosticEvent } = common;
  const resolveModelConfig = () => modelConfig;
  switch (config.type) {
    case "gemini": {
      const geminiConfig = config as GeminiProviderConfig;
      const modelConfig = resolveModelConfig();
      return new GeminiProvider({
        model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        apiKey: geminiConfig.apiKey,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    case "xai": {
      const xaiConfig = config as XaiProviderConfig;
      const modelConfig = resolveModelConfig();
      return new XaiProvider({
        model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        apiKey: xaiConfig.apiKey,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    case "cloudflare": {
      const cloudflareConfig = config as CloudflareProviderConfig;
      const modelConfig = resolveModelConfig();
      return new CloudflareProvider({
        model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        apiKey: cloudflareConfig.apiKey,
        accountId: cloudflareConfig.accountId,
        gatewayId: cloudflareConfig.gatewayId,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    case "anthropic": {
      const anthropicConfig = config as AnthropicProviderConfig;
      const modelConfig = resolveModelConfig();
      return new AnthropicProvider({
        model,
        contextWindowTokens: modelConfig.contextWindowTokens,
        apiKey: anthropicConfig.apiKey,
        retryConfig,
        onDiagnosticEvent,
      });
    }
    default:
      throw new Error(
        `Unknown provider type: "${config.type}". Valid providers: ${providerTypes.join(", ")}`,
      );
  }
}
