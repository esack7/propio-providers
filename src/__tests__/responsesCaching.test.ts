import { createProvider } from "../factory.js";
import { OpenRouterTestFixture } from "./openrouterTestHelpers.js";
import type { ChatRequest } from "../types.js";

const originalFetch = globalThis.fetch;
afterEach(() => {
  globalThis.fetch = originalFetch;
});

function provider(type: "openai" | "meta", model: string) {
  return createProvider({
    name: type,
    type,
    apiKey: "fixture",
    defaultModel: model,
    models: [{ key: model, name: model, contextWindowTokens: 128000 }],
  });
}
async function drain(type: "openai" | "meta", request: ChatRequest) {
  for await (const _ of provider(type, request.model).streamChat(request)) {
    /* drain */
  }
}

test.each(["openai", "meta"] as const)(
  "%s sends independent cache hints and retains measured reads",
  async (type) => {
    const model = type === "openai" ? "gpt-5.5" : "muse-spark-1.1";
    const fetchMock = jest.fn().mockImplementation(async () => ({
      ok: true,
      status: 200,
      body: OpenRouterTestFixture.createSseStream([
        'data: {"type":"response.completed","response":{"id":"r","status":"completed","output":[],"usage":{"input_tokens":20,"output_tokens":1,"input_tokens_details":{"cached_tokens":0}}}}\n\n',
      ]),
    }));
    globalThis.fetch = fetchMock as typeof fetch;
    await drain(type, {
      model,
      messages: [
        { role: "system", content: "Stable" },
        { role: "user", content: "Hi" },
      ],
      providerOptions: {
        provider: type,
        promptCacheKey: "opaque-session",
        promptCacheRetention: "24h",
      },
    });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject({
      model,
      prompt_cache_key: "opaque-session",
      prompt_cache_retention: "24h",
    });
    expect(
      provider(type, model).getCapabilities().features?.promptCaching,
    ).toMatchObject({
      support: "supported",
      readTokens: "supported",
      writeTokens: "unknown",
    });
  },
);

test("unsupported explicit hints fail before submission", async () => {
  const fetchMock = jest.fn();
  globalThis.fetch = fetchMock;
  await expect(
    drain("openai", {
      model: "unknown",
      messages: [],
      providerOptions: { provider: "openai", promptCacheKey: "key" },
    }),
  ).rejects.toThrow("cache controls");
  expect(fetchMock).not.toHaveBeenCalled();
});

test("explicit OpenAI boundary preserves developer authority", async () => {
  const fetchMock = jest.fn().mockResolvedValue({
    ok: true,
    status: 200,
    body: OpenRouterTestFixture.createSseStream([]),
  });
  globalThis.fetch = fetchMock;
  await drain("openai", {
    model: "gpt-5.5",
    messages: [
      { role: "system", content: "Stable" },
      { role: "system", content: "Runtime" },
    ],
    cacheCheckpoint: { systemMessageIndex: 0 },
  });
  expect(JSON.parse(fetchMock.mock.calls[0][1].body).input[0]).toEqual({
    role: "developer",
    content: [
      { type: "input_text", text: "Stable", prompt_cache_breakpoint: true },
    ],
  });
});

test.each(["openai", "meta", "plan"] as const)(
  "%s keeps its transport and credentials across cache miss and tool continuation",
  async (mode) => {
    const records: any[] = [];
    const fetchMock = jest
      .fn()
      .mockImplementation(
        async () =>
          new Response(
            `data: ${JSON.stringify({ type: "response.completed", response: { status: "completed", output: [], usage: { input_tokens: 40, output_tokens: 2, input_tokens_details: { cached_tokens: fetchMock.mock.calls.length === 1 ? 0 : 20 } } } })}\n\n`,
          ),
      );
    globalThis.fetch = fetchMock;
    const model = mode === "meta" ? "muse-spark-1.1" : "gpt-5.5";
    const { OpenAiSubscriptionProvider } =
      await import("../providers/openaiSubscription.js");
    const instance =
      mode === "plan"
        ? new OpenAiSubscriptionProvider({
            model,
            contextWindowTokens: 128000,
            getAccessToken: async () => "selected-account-token",
          })
        : provider(mode, model);
    const base: ChatRequest = {
      model,
      messages: [
        { role: "system", content: "Stable" },
        { role: "user", content: "Lookup" },
      ],
      trace: {
        sessionId: "s",
        runId: "r",
        turnId: "t",
        requestId: "q",
        purpose: "answer",
        operationId: "op",
      },
      onTraceEvent: (event) => {
        records.push(event);
      },
    };
    for await (const _ of instance.streamChat(base)) {
      /* drain */
    }
    for await (const _ of instance.streamChat({
      ...base,
      messages: [
        ...base.messages,
        {
          role: "assistant",
          content: "",
          toolCalls: [
            { id: "call", function: { name: "lookup", arguments: {} } },
          ],
        },
        { role: "tool", content: "Result", toolCallId: "call" },
      ],
    })) {
      /* drain */
    }
    const bodies = fetchMock.mock.calls.map((call) => JSON.parse(call[1].body));
    expect(bodies[1].input[0]).toEqual(bodies[0].input[0]);
    expect(bodies[1].input).toContainEqual({
      type: "function_call_output",
      call_id: "call",
      output: "Result",
    });
    expect(fetchMock.mock.calls[1][0]).toEqual(fetchMock.mock.calls[0][0]);
    expect(fetchMock.mock.calls[1][1].headers.Authorization).toBe(
      mode === "plan" ? "Bearer selected-account-token" : "Bearer fixture",
    );
    expect(
      records
        .filter((event) => event.type === "provider_usage_reported")
        .map((event) => event.usage.cacheReadInputTokens),
    ).toEqual([0, 20]);
    if (mode === "plan") {
      expect(
        instance.getCapabilities().features?.promptCaching.controls,
      ).toEqual([]);
      await expect(
        (async () => {
          for await (const _ of instance.streamChat({
            ...base,
            cacheCheckpoint: { systemMessageIndex: 0 },
          })) {
            /* drain */
          }
        })(),
      ).rejects.toThrow("checkpoint support");
      expect(fetchMock).toHaveBeenCalledTimes(2);
    }
  },
);

test.each(["gpt-5.5", "gpt-5.5-2026-04-23", "gpt-6-future"])(
  "%s retains configured temperature handling",
  async (model) => {
    const fetchMock = jest
      .fn()
      .mockResolvedValue({
        ok: true,
        status: 200,
        body: OpenRouterTestFixture.createSseStream([]),
      });
    globalThis.fetch = fetchMock;
    await drain("openai", {
      model,
      messages: [{ role: "user", content: "Hi" }],
      providerOptions: { provider: "openai", temperature: 0.5 },
    });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body).temperature).toBe(0.5);
  },
);
