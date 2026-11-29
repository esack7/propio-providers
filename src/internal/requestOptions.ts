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
  if (choice !== undefined) {
    if (typeof choice === "object" && choice !== null) {
      if (
        Object.keys(choice).length !== 1 ||
        typeof choice.name !== "string" ||
        !request.tools?.some((tool) => tool.function.name === choice.name)
      )
        fail("toolChoice.name must name a tool in request.tools");
    } else if (!["auto", "none", "required"].includes(choice as string))
      fail("toolChoice must be auto, none, required or { name }");
    if (choice !== "none" && !request.tools?.length)
      fail("toolChoice requires request.tools");
    if (transport === "ollama_chat" || transport === "chatgpt_responses")
      fail(`explicit toolChoice is not supported on ${transport}; omit it`);
  }
  if (
    transport === "messages" &&
    request.requestReasoning &&
    (choice === "required" || typeof choice === "object")
  )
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
  if (typeof options !== "object" || options === null || Array.isArray(options))
    fail("providerOptions must be a discriminated options object");
  if (options.provider !== provider)
    fail(`providerOptions.provider must be ${provider}`);
  const field = provider === "ollama" ? "keepAlive" : "temperature";
  if (Object.keys(options).some((key) => key !== "provider" && key !== field))
    fail(`providerOptions only accepts provider and ${field}`);
  if (transport === "chatgpt_responses")
    fail("providerOptions are not supported on ChatGPT plan access");
  const value = (options as unknown as Record<string, unknown>)[field];
  if (
    value !== undefined &&
    field === "temperature" &&
    ((provider === "anthropic" && request.requestReasoning) ||
      (provider === "openai" && /^(gpt-5|o[134])/.test(request.model)))
  )
    fail(
      "temperature is not supported with the selected reasoning mode/model; omit it",
    );
  const upper = provider === "anthropic" || provider === "bedrock" ? 1 : 2;
  if (
    value !== undefined &&
    (typeof value !== "number" ||
      !Number.isFinite(value) ||
      value < 0 ||
      (field === "temperature" && value > upper))
  )
    fail(
      `${field} must be a finite number between 0 and ${field === "temperature" ? upper : "Infinity"}`,
    );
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
  if (choice !== undefined)
    fields.tool_choice =
      typeof choice === "object"
        ? transport === "messages"
          ? { type: "tool", name: choice.name }
          : transport === "responses"
            ? { type: "function", name: choice.name }
            : { type: "function", function: { name: choice.name } }
        : transport === "messages"
          ? { type: choice === "required" ? "any" : choice }
          : choice;
  return fields;
}
