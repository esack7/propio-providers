import { createProvider } from "../factory.js";
import type { ProviderConfig } from "../config.js";

const rows = [
  ["anthropic", "claude-opus-4-1", "messages", "checkpoint"],
  ["bedrock", "amazon.nova-pro-v1:0", "converse_stream", "checkpoint"],
  ["ollama", "local", "ollama_chat", undefined],
  ["openrouter", "openai/gpt-4.1", "chat_completions", "implicit"],
  ["openai", "gpt-4.1", "responses", "implicit"],
  ["openai-chatgpt", "selected", "chatgpt_responses", "implicit"],
  ["meta", "muse-spark-1.1", "responses", "implicit"],
  ["gemini", "gemini-2.5-pro", "chat_completions", "reference"],
  ["xai", "grok-4", "chat_completions_or_responses", "implicit"],
  ["cloudflare", "cf/moonshotai/kimi-k2.6", "chat_completions", "implicit"],
] as const;

test.each(rows)("factory matrix: %s", (mode, model, transport, mechanism) => {
  const config = {
    name: mode,
    type: mode === "openai-chatgpt" ? "openai" : mode,
    apiKey: mode === "openai-chatgpt" ? undefined : "fixture",
    accountId: "fixture",
    region: "us-east-1",
    ...(mode === "openai-chatgpt"
      ? { auth: { mode: "chatgpt", accountId: "fixture" } }
      : {}),
    defaultModel: model,
    models: [{ name: model, key: model, contextWindowTokens: 8192 }],
  } as ProviderConfig;
  const provider = createProvider(
    config,
    undefined,
    undefined,
    false,
    undefined,
    {
      openAiCredentialSource: () => ({ getAccessToken: async () => "fixture" }),
    },
  );
  const features = provider.getCapabilities().features!;
  expect(features.model).toBe(model);
  expect(features.transport).toBe(transport);
  if (mechanism) expect(features.promptCaching.mechanisms).toContain(mechanism);
  else expect(features.promptCaching.readTokens).toBe("unknown");
  for (const field of [
    "toolCalling",
    "parallelToolCalls",
    "exposedReasoning",
    "structuredOutput",
    "usage",
  ] as const)
    expect(["supported", "unsupported", "unknown"]).toContain(features[field]);
  expect(provider.getCapabilities("unknown-model").features?.model).toBe(
    "unknown-model",
  );
});
