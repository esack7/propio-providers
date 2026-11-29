import { createProvider } from "../factory.js";
import { OpenRouterTestFixture } from "./openrouterTestHelpers.js";
import type { ChatRequest } from "../types.js";

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

function fixture(
  type: "gemini" | "openrouter" | "xai" | "cloudflare",
  model: string,
  fallbackModels?: string[],
) {
  return createProvider({
    name: type,
    type,
    apiKey: "fixture",
    accountId: "fixture",
    defaultModel: model,
    models: [{ key: model, name: model, contextWindowTokens: 128000 }],
    ...(fallbackModels ? { fallbackModels } : {}),
  });
}
async function drain(
  provider: ReturnType<typeof fixture>,
  request: ChatRequest,
) {
  for await (const _ of provider.streamChat(request)) {
    /* drain */
  }
}
function transport(responses = false) {
  const mock = jest.fn().mockImplementation(async () => ({
    ok: true,
    status: 200,
    body: OpenRouterTestFixture.createSseStream(
      responses
        ? [
            'data: {"type":"response.output_text.delta","delta":"ok"}\n\n',
            'data: {"type":"response.completed","response":{"status":"completed"}}\n\n',
          ]
        : [
            'data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
            "data: [DONE]\n\n",
          ],
    ),
  }));
  globalThis.fetch = mock as typeof fetch;
  return mock;
}

test.each([false, true])(
  "xAI affinity uses actual selected transport, reasoning=%s",
  async (requestReasoning) => {
    const mock = transport(requestReasoning);
    await drain(fixture("xai", "grok-4"), {
      model: "grok-4",
      messages: [{ role: "user", content: "hi" }],
      requestReasoning,
      providerOptions: { provider: "xai", conversationId: "opaque" },
    });
    expect(mock.mock.calls[0][0]).toBe(
      `https://api.x.ai/v1/${requestReasoning ? "responses" : "chat/completions"}`,
    );
    expect(mock.mock.calls[0][1].headers["x-grok-conv-id"]).toBe("opaque");
    expect(mock).toHaveBeenCalledTimes(1);
    expect(JSON.parse(mock.mock.calls[0][1].body).model).toBe("grok-4");
  },
);

test("Cloudflare affinity stays on Workers AI chat completions", async () => {
  const mock = transport();
  await drain(
    fixture("cloudflare", "cf/meta/llama-3.3-70b-instruct-fp8-fast"),
    {
      model: "cf/meta/llama-3.3-70b-instruct-fp8-fast",
      messages: [{ role: "user", content: "hi" }],
      providerOptions: { provider: "cloudflare", sessionAffinity: "opaque" },
    },
  );
  expect(mock.mock.calls[0][0]).toBe(
    "https://api.cloudflare.com/client/v4/accounts/fixture/ai/v1/chat/completions",
  );
  expect(mock.mock.calls[0][1].headers["x-session-affinity"]).toBe("opaque");
});

test("Gemini cache reference owns instructions and tools", async () => {
  const mock = transport();
  const provider = fixture("gemini", "gemini-2.5-flash");
  const request: ChatRequest = {
    model: "gemini-2.5-flash",
    messages: [{ role: "user", content: "hi" }],
    providerOptions: {
      provider: "gemini",
      cachedContent: "cachedContents/opaque",
    },
  };
  await drain(provider, request);
  expect(mock.mock.calls[0][0]).toBe(
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
  );
  expect(JSON.parse(mock.mock.calls[0][1].body).cached_content).toBe(
    "cachedContents/opaque",
  );
  await expect(
    drain(provider, {
      ...request,
      messages: [{ role: "system", content: "duplicate" }],
    }),
  ).rejects.toThrow("owns system instructions");
  expect(mock).toHaveBeenCalledTimes(1);
});

test("OpenRouter validates actual fallback route before submitting checkpoints", async () => {
  const mock = transport();
  const request: ChatRequest = {
    model: "anthropic/claude-sonnet-4-6",
    messages: [
      { role: "system", content: "stable" },
      { role: "user", content: "hi" },
    ],
    cacheCheckpoint: { systemMessageIndex: 0 },
    providerOptions: { provider: "openrouter", sessionId: "opaque" },
  };
  await expect(
    drain(fixture("openrouter", request.model, ["unknown/model"]), request),
  ).rejects.toThrow("checkpoint");
  expect(mock).not.toHaveBeenCalled();
  await drain(fixture("openrouter", "unknown/model", [request.model]), {
    ...request,
    model: "unknown/model",
  });
  expect(mock).toHaveBeenCalledTimes(1);
  expect(mock.mock.calls[0][0]).toBe(
    "https://openrouter.ai/api/v1/chat/completions",
  );
  const body = JSON.parse(mock.mock.calls[0][1].body);
  expect(body).toMatchObject({
    model: request.model,
    models: [request.model],
    session_id: "opaque",
    messages: [
      {
        role: "system",
        content: [
          {
            type: "text",
            text: "stable",
            cache_control: { type: "ephemeral" },
          },
        ],
      },
      { role: "user", content: "hi" },
    ],
  });
});

test.each(["gemini", "openrouter", "xai", "cloudflare"] as const)(
  "%s preserves absent, zero and positive cache reads on chat route",
  async (type) => {
    const model = {
      gemini: "gemini-2.5-flash",
      openrouter: "anthropic/claude-sonnet-4-6",
      xai: "grok-4",
      cloudflare: "cf/meta/llama-3.3-70b-instruct-fp8-fast",
    }[type];
    for (const count of [undefined, 0, 20]) {
      const records: import("../trace.js").ProviderTraceEvent[] = [];
      const mock = jest.fn().mockImplementation(async () => ({
        ok: true,
        status: 200,
        body: OpenRouterTestFixture.createSseStream([
          `data: ${JSON.stringify({ id: "r", model, choices: [{ delta: { content: "ok" }, finish_reason: "stop" }], usage: { prompt_tokens: 30, completion_tokens: 1, total_tokens: 31, prompt_tokens_details: { cached_tokens: count, cache_write_tokens: count } } })}\n\n`,
          "data: [DONE]\n\n",
        ]),
      }));
      globalThis.fetch = mock as typeof fetch;
      await drain(fixture(type, model), {
        model,
        messages: [{ role: "user", content: "hi" }],
        trace: {
          sessionId: "s",
          runId: "r",
          turnId: "t",
          requestId: "q",
          operationId: "op",
          purpose: "answer",
        },
        onTraceEvent: (event) => records.push(event),
      });
      const usage = records.filter(
        (event) => event.type === "provider_usage_reported",
      );
      expect(usage).toHaveLength(1);
      expect(usage[0]).toMatchObject({
        usage: { inputTokens: 30, totalTokens: 31 },
      });
      expect(usage[0]!.usage.cacheReadInputTokens).toBe(count);
    }
  },
);

test("OpenRouter capabilities intersect configured fallback routes", () => {
  const provider = fixture("openrouter", "anthropic/claude-sonnet-4-6", [
    "anthropic/claude-sonnet-4-6",
    "unknown/model",
  ]);
  expect(provider.getCapabilities().features?.promptCaching).toMatchObject({
    support: "unknown",
    controls: ["sessionId"],
    mechanisms: [],
  });
});

test.each(["gemini", "openrouter", "xai", "cloudflare"] as const)(
  "%s rejects mismatched controls before I/O",
  async (type) => {
    const mock = transport();
    await expect(
      drain(fixture(type, "unknown-model"), {
        model: "unknown-model",
        messages: [{ role: "user", content: "hi" }],
        providerOptions: { provider: type === "gemini" ? "xai" : "gemini" },
      }),
    ).rejects.toThrow("providerOptions.provider");
    expect(mock).not.toHaveBeenCalled();
  },
);
