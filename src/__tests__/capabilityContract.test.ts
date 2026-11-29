import { createProvider } from "../factory.js";
import type { ProviderConfig } from "../config.js";

const transports: Record<string, string> = {
  anthropic: "messages",
  bedrock: "converse_stream",
  ollama: "ollama_chat",
  openrouter: "chat_completions",
  openai: "responses",
  meta: "responses",
  gemini: "chat_completions",
  xai: "chat_completions_or_responses",
  cloudflare: "chat_completions",
};

const types = [
  "anthropic",
  "bedrock",
  "ollama",
  "openrouter",
  "openai",
  "meta",
  "gemini",
  "xai",
  "cloudflare",
] as const;

describe("factory capability contract", () => {
  test.each(types)("%s describes the selected and unknown model", (type) => {
    const provider = createProvider({
      name: type,
      type,
      models: [
        { name: "Fixture", key: "fixture-model", contextWindowTokens: 8192 },
      ],
      defaultModel: "fixture-model",
      apiKey: "fixture",
      accountId: "fixture",
      region: "us-east-1",
    } as ProviderConfig);
    const capabilities = provider.getCapabilities();
    expect(capabilities.contextWindowTokens).toBe(8192);
    expect(capabilities.features?.model).toBe("fixture-model");
    expect(capabilities.features?.transport).toBe(transports[type]);
    const unknown = provider.getCapabilities("unknown-future-model").features!;
    expect(unknown.model).toBe("unknown-future-model");
    expect(unknown.transport).toBe(transports[type]);
    expect(unknown.toolCalling).toBe("unknown");
    expect(unknown.parallelToolCalls).toBe("unknown");
    expect(unknown.exposedReasoning).toBe("unknown");
    expect(unknown.structuredOutput).toBe("unknown");
    const affinityControls: Record<string, string[]> = {
      openrouter: ["sessionId"],
      xai: ["conversationId"],
      cloudflare: ["sessionAffinity"],
    };
    expect(unknown.promptCaching.controls).toEqual(
      affinityControls[type] ?? [],
    );
    expect(unknown.promptCaching.mechanisms).toEqual([]);
    expect(unknown.promptCaching.support).toBe("unknown");
    expect(unknown.usage).toBe("supported");
  });

  test("exact-model declarations do not leak to unknown models", async () => {
    const provider = createProvider({
      name: "configured",
      type: "openai",
      apiKey: "fixture",
      models: [
        {
          name: "Known",
          key: "known",
          contextWindowTokens: 8192,
          capabilities: {
            toolCalling: "unsupported",
            structuredOutput: "supported",
          },
        },
      ],
      defaultModel: "known",
    });
    expect(provider.getCapabilities().features?.structuredOutput).toBe(
      "supported",
    );
    expect(
      provider.getCapabilities("different").features?.structuredOutput,
    ).toBe("unknown");
    const stream = provider.streamChat({
      model: "known",
      messages: [],
      toolChoice: "required",
    });
    await expect(stream[Symbol.asyncIterator]().next()).rejects.toThrow(
      "does not support",
    );
  });

  test("ChatGPT access describes its independent transport", () => {
    const provider = createProvider(
      {
        name: "plan",
        type: "openai",
        auth: { mode: "chatgpt", accountId: "selected" },
        models: [
          { name: "Fixture", key: "fixture", contextWindowTokens: 8192 },
        ],
        defaultModel: "fixture",
      },
      undefined,
      undefined,
      false,
      undefined,
      {
        openAiCredentialSource: () => ({
          getAccessToken: async () => "fixture",
        }),
      },
    );
    expect(provider.getCapabilities().features?.transport).toBe(
      "chatgpt_responses",
    );
    expect(
      provider.getCapabilities().features?.requestControls.outputTokenLimit,
    ).toBe("unsupported");
  });
});
