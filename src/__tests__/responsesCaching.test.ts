import { createProvider } from "../factory.js";
import { OpenRouterTestFixture } from "./openrouterTestHelpers.js";
import { ProviderInvalidRequestError, type ChatRequest } from "../types.js";
import { OpenAiSubscriptionProvider } from "../providers/openaiSubscription.js";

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
    model: "gpt-5.6",
    messages: [
      { role: "system", content: "" },
      { role: "system", content: "Stable" },
      { role: "system", content: "  " },
      { role: "system", content: "Runtime" },
    ],
    cacheCheckpoint: { systemMessageIndex: 1 },
  });
  expect(JSON.parse(fetchMock.mock.calls[0][1].body).input[0]).toEqual({
    role: "developer",
    content: [
      {
        type: "input_text",
        text: "Stable",
        prompt_cache_breakpoint: { mode: "explicit" },
      },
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
    const fetchMock = jest.fn().mockResolvedValue({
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

test.each([
  ["gpt-5", "24h"],
  ["gpt-4.1", "24h"],
  ["gpt-5.1-codex-mini", "24h"],
  ["gpt-5.1-codex-max", "24h"],
  ["gpt-5-chat-latest", "in-memory"],
  ["gpt-5-pro", "in-memory"],
] as const)(
  "%s forwards documented cache controls",
  async (model, retention) => {
    const fetchMock = jest.fn().mockResolvedValue({
      ok: true,
      status: 200,
      body: OpenRouterTestFixture.createSseStream([]),
    });
    globalThis.fetch = fetchMock;
    await drain("openai", {
      model,
      messages: [{ role: "user", content: "Hi" }],
      providerOptions: {
        provider: "openai",
        promptCacheKey: "shared-prefix",
        promptCacheRetention: retention,
      },
    });
    expect(JSON.parse(fetchMock.mock.calls[0][1].body)).toMatchObject({
      prompt_cache_key: "shared-prefix",
      prompt_cache_retention:
        retention === "in-memory" ? "in_memory" : retention,
    });
    expect(
      provider("openai", model).getCapabilities().features?.promptCaching
        .controls,
    ).toContain("promptCacheKey");
  },
);

test.each([
  { providerOptions: { provider: "openai", promptCacheKey: "" } },
  { providerOptions: { provider: "openai", promptCacheKey: "   " } },
  { providerOptions: { provider: "openai", promptCacheKey: "x".repeat(65) } },
  { providerOptions: { provider: "openai", promptCacheRetention: "forever" } },
  {
    model: "gpt-4o",
    providerOptions: { provider: "openai", promptCacheRetention: "24h" },
  },
  { cacheCheckpoint: { systemMessageIndex: 0, ttl: "5m" } },
  { model: "gpt-4.1", cacheCheckpoint: { systemMessageIndex: 0 } },
])("invalid cache request fails before I/O: %j", async (overrides) => {
  const fetchMock = jest.fn();
  globalThis.fetch = fetchMock;
  await expect(
    drain("openai", {
      model: "gpt-5.5",
      messages: [{ role: "system", content: "Stable" }],
      ...overrides,
    } as ChatRequest),
  ).rejects.toThrow();
  expect(fetchMock).not.toHaveBeenCalled();
});

test.each([
  "gpt-5",
  "gpt-5-2025-08-07",
  "gpt-5-mini",
  "gpt-5-nano",
  "gpt-5-pro",
  "gpt-5-codex",
  "o1-pro",
  "o3",
  "o3-pro",
  "o3-pro-2025-06-10",
  "o3-deep-research",
  "o4-mini-deep-research",
])("%s rejects temperature before submission", async (model) => {
  const fetchMock = jest.fn();
  globalThis.fetch = fetchMock;
  await expect(
    drain("openai", {
      model,
      messages: [{ role: "user", content: "Hi" }],
      providerOptions: { provider: "openai", temperature: 0.5 },
    }),
  ).rejects.toThrow("temperature is not supported");
  expect(fetchMock).not.toHaveBeenCalled();
});

test("plan retry retains the selected account without API-key fallback", async () => {
  const previousApiKey = process.env.OPENAI_API_KEY;
  process.env.OPENAI_API_KEY = "api-billing-sentinel";
  try {
    const fetchMock = jest
      .fn()
      .mockResolvedValueOnce(new Response("rate limit", { status: 429 }))
      .mockResolvedValueOnce(
        new Response(
          'data: {"type":"response.completed","response":{"status":"completed","output":[]}}\n\n',
        ),
      );
    globalThis.fetch = fetchMock;
    const getAccessToken = jest
      .fn()
      .mockResolvedValue("selected-account-token");
    const instance = new OpenAiSubscriptionProvider({
      model: "gpt-5.5",
      contextWindowTokens: 128000,
      getAccessToken,
      retryConfig: { maxRetries: 1, consecutive529Limit: 2, baseDelayMs: 0 },
    });
    for await (const _ of instance.streamChat({
      model: "gpt-5.5",
      messages: [{ role: "system", content: "Stable" }],
    })) {
      /* drain */
    }
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(getAccessToken).toHaveBeenCalledTimes(2);
    for (const [url, init] of fetchMock.mock.calls) {
      expect(url).toBe("https://api.openai.com/v1/responses");
      expect(init.headers.Authorization).toBe("Bearer selected-account-token");
      expect(JSON.stringify(init)).not.toContain("api-billing-sentinel");
    }
  } finally {
    if (previousApiKey === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = previousApiKey;
  }
});

test("API cache rejection preserves credentials and does not retry", async () => {
  const fetchMock = jest.fn().mockResolvedValue(
    new Response(
      JSON.stringify({
        error: {
          message: "Cache retention rejected",
          param: "prompt_cache_retention",
        },
      }),
      { status: 400 },
    ),
  );
  globalThis.fetch = fetchMock;
  await expect(
    drain("openai", {
      model: "gpt-5.5",
      messages: [{ role: "system", content: "Stable" }],
      providerOptions: { provider: "openai", promptCacheRetention: "24h" },
    }),
  ).rejects.toBeInstanceOf(ProviderInvalidRequestError);
  expect(fetchMock).toHaveBeenCalledTimes(1);
  const [url, init] = fetchMock.mock.calls[0];
  expect(url).toBe("https://api.openai.com/v1/responses");
  expect(init.headers.Authorization).toBe("Bearer fixture");
  expect(JSON.parse(init.body).prompt_cache_retention).toBe("24h");
});

test.each(["gpt-5.6", "gpt-5.6-2026-09-01", "gpt-6.1-sol", "gpt-6.2-astra"])(
  "%s sends native mode and generation-specific lifetimes",
  async (model) => {
    for (const ttl of ["30m", "12h"] as const) {
      const fetchMock = jest
        .fn()
        .mockResolvedValue(
          new Response(
            'data: {"type":"response.completed","response":{"status":"completed","output":[],"usage":{"input_tokens":30,"input_tokens_details":{"cached_tokens":0,"cache_write_tokens":20}}}}\n\n',
          ),
        );
      globalThis.fetch = fetchMock;
      const records: any[] = [];
      await drain("openai", {
        model,
        messages: [{ role: "system", content: "Stable" }],
        cacheCheckpoint: { systemMessageIndex: 0 },
        providerOptions: {
          provider: "openai",
          promptCacheOptions: { mode: "explicit", ttl },
        },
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
      });
      expect(
        JSON.parse(fetchMock.mock.calls[0][1].body).prompt_cache_options,
      ).toEqual({ mode: "explicit", ttl });
      expect(
        records.find((event) => event.type === "provider_usage_reported").usage,
      ).toMatchObject({
        inputTokens: 30,
        cacheReadInputTokens: 0,
        cacheWriteInputTokens: 20,
      });
      expect(
        provider("openai", model).getCapabilities().features?.promptCaching
          .writeTokens,
      ).toBe("supported");
    }
  },
);

test.each([
  ["gpt-5.5", { promptCacheOptions: { ttl: "12h" } }],
  ["gpt-5.5", { promptCacheRetention: "in-memory" }],
  ["gpt-5.6", { promptCacheRetention: "24h" }],
  ["gpt-5.6", { promptCacheOptions: { ttl: "24h" } }],
  ["gpt-5.6", { promptCacheOptions: { mode: "explicit" } }],
  ["gpt-5.6", { promptCacheOptions: { extra: true } }],
])("rejects generation-mismatched options on %s", async (model, options) => {
  const fetchMock = jest.fn();
  globalThis.fetch = fetchMock;
  await expect(
    drain("openai", {
      model,
      messages: [{ role: "user", content: "Hi" }],
      providerOptions: { provider: "openai", ...options },
    } as ChatRequest),
  ).rejects.toThrow();
  expect(fetchMock).not.toHaveBeenCalled();
});

test.each(["30m", "12h"] as const)(
  "automatic mode accepts %s TTL",
  async (ttl) => {
    const fetchMock = jest.fn().mockResolvedValue(new Response(""));
    globalThis.fetch = fetchMock;
    await drain("openai", {
      model: "gpt-5.6",
      messages: [
        { role: "system", content: "Stable" },
        { role: "user", content: "Hi" },
      ],
      providerOptions: {
        provider: "openai",
        promptCacheOptions: { mode: "implicit", ttl },
      },
    });
    const body = JSON.parse(fetchMock.mock.calls[0][1].body);
    expect(body.prompt_cache_options).toEqual({ mode: "implicit", ttl });
    expect(JSON.stringify(body.input)).not.toContain("prompt_cache_breakpoint");
  },
);
