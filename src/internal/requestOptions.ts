import { geminiCacheEligible } from "./capabilities.js";
import { validateResponsesCacheOptions } from "./responsesCaching.js";
import { validateCacheCheckpoint } from "./cacheCheckpoints.js";
import { ProviderInvalidRequestError, type ChatRequest } from "../types.js";

export type RequestTransport =
  | "chat_completions"
  | "responses"
  | "messages"
  | "converse_stream"
  | "ollama_chat"
  | "chatgpt_responses";

/** Validate before credentials, retries or transport I/O. */
export function validateRequestOptions(
  request: ChatRequest,
  provider: string,
  transport: RequestTransport,
): void {
  const fail = (message: string): never => {
    throw new ProviderInvalidRequestError(`${provider}: ${message}`);
  };
  if (
    request.maxOutputTokens !== undefined &&
    (!Number.isSafeInteger(request.maxOutputTokens) ||
      request.maxOutputTokens <= 0)
  )
    fail("maxOutputTokens must be a positive safe integer");
  validateCacheCheckpoint(
    request,
    transport === "chatgpt_responses" ? "openai-chatgpt" : provider,
  );
  validateToolChoice(request, transport, fail);
  if (
    transport === "chatgpt_responses" &&
    request.maxOutputTokens !== undefined
  )
    fail("maxOutputTokens is not supported on ChatGPT plan access; omit it");
  validateProviderOptions(request, provider, transport, fail);
}

function validateToolChoice(
  request: ChatRequest,
  transport: RequestTransport,
  fail: (message: string) => never,
): void {
  const choice = request.toolChoice;
  if (choice === undefined) return;
  validateChoiceValue(request, fail);
  if (choice !== "none" && !request.tools?.length)
    fail("toolChoice requires request.tools");
  if (["ollama_chat", "chatgpt_responses"].includes(transport))
    fail(`explicit toolChoice is not supported on ${transport}; omit it`);
  if (transport === "converse_stream" && choice === "none")
    fail(
      "toolChoice none is not supported by Bedrock Converse; omit it or select another provider",
    );
  validateForcedToolChoice(request, transport, fail);
}

function validateForcedToolChoice(
  request: ChatRequest,
  transport: RequestTransport,
  fail: (message: string) => never,
): void {
  const forced =
    request.toolChoice === "required" || typeof request.toolChoice === "object";
  if (transport === "messages" && request.requestReasoning && forced)
    fail("forced toolChoice cannot be combined with requestReasoning");
}

function validateProviderOptions(
  request: ChatRequest,
  provider: string,
  transport: RequestTransport,
  fail: (message: string) => never,
): void {
  const options = request.providerOptions;
  if (options === undefined) return;
  const field = provider === "ollama" ? "keepAlive" : "temperature";
  validateOptionsShape(options, provider, field, fail);
  if (transport === "chatgpt_responses")
    fail("providerOptions are not supported on ChatGPT plan access");
  validateResponsesCacheOptions(request, provider);
  validateRoutedOptions(request, provider, fail);
  const value = (options as unknown as Record<string, unknown>)[field];
  if (value === undefined) return;
  validateTemperatureMode(request, provider, field, fail);
  validateOptionNumber(value, provider, field, fail);
}

function validateOptionsShape(
  options: NonNullable<ChatRequest["providerOptions"]>,
  provider: string,
  field: string,
  fail: (message: string) => never,
): void {
  if (typeof options !== "object" || options === null || Array.isArray(options))
    fail("providerOptions must be a discriminated options object");
  if (options.provider !== provider)
    fail(`providerOptions.provider must be ${provider}`);
  const allowed = [
    "provider",
    field,
    ...routedOptionNames(provider),
    ...(provider === "openai" ? ["promptCacheOptions"] : []),
    ...(["openai", "meta"].includes(provider)
      ? ["promptCacheKey", "promptCacheRetention"]
      : []),
  ];
  if (Object.keys(options).some((key) => !allowed.includes(key)))
    fail(`providerOptions only accepts ${allowed.join(", ")}`);
}

function validateChoiceValue(
  request: ChatRequest,
  fail: (message: string) => never,
): void {
  const choice = request.toolChoice;
  if (typeof choice !== "object" || choice === null) {
    if (!["auto", "none", "required"].includes(choice as string))
      fail("toolChoice must be auto, none, required or { name }");
    return;
  }
  if (Object.keys(choice).length !== 1 || typeof choice.name !== "string")
    fail("toolChoice.name must name a tool in request.tools");
  if (!request.tools?.some((tool) => tool.function.name === choice.name))
    fail("toolChoice.name must name a tool in request.tools");
}

// Exact legacy reasoning families; newer configured models keep their controls.
// https://developers.openai.com/api/docs/guides/reasoning
const noTemperatureModels = new Set([
  "gpt-5",
  "gpt-5-mini",
  "gpt-5-nano",
  "gpt-5-pro",
  "gpt-5-codex",
  "o1",
  "o1-mini",
  "o1-preview",
  "o1-pro",
  "o3",
  "o3-mini",
  "o3-pro",
  "o3-deep-research",
  "o4",
  "o4-mini",
  "o4-mini-deep-research",
]);

function validateTemperatureMode(
  request: ChatRequest,
  provider: string,
  field: string,
  fail: (message: string) => never,
): void {
  if (field !== "temperature") return;
  const reasoning = provider === "anthropic" && request.requestReasoning;
  const reasoningModel =
    provider === "openai" &&
    noTemperatureModels.has(request.model.replace(/-\d{4}-\d{2}-\d{2}$/, ""));
  if (reasoning || reasoningModel)
    fail(
      "temperature is not supported with the selected reasoning mode/model; omit it",
    );
}

function validateOptionNumber(
  value: unknown,
  provider: string,
  field: string,
  fail: (message: string) => never,
): void {
  const upper = field === "temperature" ? temperatureUpper(provider) : Infinity;
  if (
    typeof value !== "number" ||
    !Number.isFinite(value) ||
    value < 0 ||
    value > upper
  )
    fail(`${field} must be a finite number between 0 and ${upper}`);
}

function temperatureUpper(provider: string): number {
  return ["anthropic", "bedrock"].includes(provider) ? 1 : 2;
}

export function requestOptionFields(
  request: ChatRequest,
  transport: RequestTransport,
): Record<string, unknown> {
  const fields: Record<string, unknown> = {};
  if (request.maxOutputTokens !== undefined)
    fields[transport === "responses" ? "max_output_tokens" : "max_tokens"] =
      request.maxOutputTokens;
  if (
    request.providerOptions &&
    "temperature" in request.providerOptions &&
    request.providerOptions.temperature !== undefined
  )
    fields.temperature = request.providerOptions.temperature;
  const choice = request.toolChoice;
  if (choice !== undefined && request.tools?.length)
    fields.tool_choice = serializeToolChoice(choice, transport);
  return fields;
}

function serializeToolChoice(
  choice: NonNullable<ChatRequest["toolChoice"]>,
  transport: RequestTransport,
): unknown {
  if (typeof choice !== "object") {
    if (transport === "messages")
      return { type: choice === "required" ? "any" : choice };
    return choice;
  }
  switch (transport) {
    case "messages":
      return { type: "tool", name: choice.name };
    case "responses":
      return { type: "function", name: choice.name };
    default:
      return { type: "function", function: { name: choice.name } };
  }
}

function routedOptionNames(provider: string): string[] {
  return (
    (
      {
        gemini: ["cachedContent"],
        openrouter: ["sessionId"],
        xai: ["conversationId"],
        cloudflare: ["sessionAffinity"],
      } as Record<string, string[]>
    )[provider] ?? []
  );
}

function validateRoutedOptions(
  request: ChatRequest,
  provider: string,
  fail: (message: string) => never,
): void {
  const options = request.providerOptions as unknown as Record<string, unknown>;
  for (const field of routedOptionNames(provider)) {
    const value = options[field];
    if (value === undefined) continue;
    if (
      typeof value !== "string" ||
      !value.trim() ||
      value.length > 256 ||
      /[\r\n]/.test(value)
    )
      fail(
        `${field} must be a nonempty opaque identifier of at most 256 characters`,
      );
    if (field === "cachedContent")
      validateCachedContent(request, value as string, fail);
  }
}

function validateCachedContent(
  request: ChatRequest,
  value: string,
  fail: (message: string) => never,
): void {
  if (!/^cachedContents\/[A-Za-z0-9_-]+$/.test(value))
    fail("cachedContent must be a cachedContents/resource reference");
  if (
    request.messages.some((message) => message.role === "system") ||
    request.tools?.length
  )
    fail(
      "cachedContent owns system instructions and tools; omit system messages and tools supplied by the resource",
    );
  if (!geminiCacheEligible(request.model))
    fail("cachedContent requires a documented Gemini caching model");
}
