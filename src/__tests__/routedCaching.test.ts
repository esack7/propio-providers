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
  provider?: { order: string[]; allowFallbacks: boolean },
) {
  return createProvider({
    name: type,
    type,
    apiKey: "fixture",
    accountId: "fixture",
    defaultModel: model,
    models: [{ key: model, name: model, contextWindowTokens: 128000 }],
    ...(fallbackModels ? { fallbackModels } : {}),
    ...(provider ? { provider } : {}),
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
  expect(
    JSON.parse(mock.mock.calls[0][1].body).extra_body.google.cached_content,
  ).toBe("cachedContents/opaque");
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
    model: "anthropic/claude-sonnet-4.6",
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
  await expect(
    drain(fixture("openrouter", "unknown/model", [request.model]), {
      ...request,
      model: "unknown/model",
    }),
  ).rejects.toThrow("checkpoint");
  await drain(
    fixture("openrouter", request.model, [request.model], {
      order: ["anthropic"],
      allowFallbacks: false,
    }),
    request,
  );
  expect(mock).toHaveBeenCalledTimes(1);
  expect(mock.mock.calls[0][0]).toBe(
    "https://openrouter.ai/api/v1/chat/completions",
  );
  const body = JSON.parse(mock.mock.calls[0][1].body);
  expect(body).toMatchObject({
    model: request.model,
    models: [request.model],
    session_id: "opaque",
    provider: { order: ["anthropic"], allow_fallbacks: false },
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

test.each([undefined, "1h"] as const)(
  "OpenRouter mixed checkpoint mechanisms reject ttl=%s before I/O",
  async (ttl) => {
    const mock = transport();
    const model = "anthropic/claude-sonnet-4.6";
    const provider = fixture("openrouter", model, ["openai/gpt-5.6"]);
    const caching = provider.getCapabilities().features!.promptCaching;
    expect(caching.support).toBe("unknown");
    expect(caching.mechanisms).toEqual([]);
    expect(caching.controls).not.toContain("cacheCheckpoint");
    await expect(
      drain(provider, {
        model,
        messages: [{ role: "system", content: "stable" }],
        cacheCheckpoint: { systemMessageIndex: 0, ...(ttl ? { ttl } : {}) },
      }),
    ).rejects.toThrow("same cache mechanism");
    expect(mock).not.toHaveBeenCalled();
  },
);

test.each(["gemini", "openrouter", "xai", "cloudflare"] as const)(
  "%s preserves absent, zero and positive cache reads on chat route",
  async (type) => {
    const model = {
      gemini: "gemini-2.5-flash",
      openrouter: "anthropic/claude-sonnet-4.6",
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
      expect(usage[0]!.usage!.cacheReadInputTokens).toBe(count);
      if (type === "openrouter")
        expect(usage[0]!.usage!.cacheWriteInputTokens).toBe(count);
    }
  },
);

test("OpenRouter capabilities intersect configured fallback routes", () => {
  const provider = fixture("openrouter", "anthropic/claude-sonnet-4.6", [
    "anthropic/claude-sonnet-4.6",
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

const traceIdentity = {
  sessionId: "s",
  runId: "r",
  turnId: "t",
  requestId: "q",
  operationId: "op",
  purpose: "answer" as const,
};

test.each([false, true])(
  "xAI regional fallback retains affinity, responses=%s",
  async (requestReasoning) => {
    const mock = transport(requestReasoning);
    mock.mockRejectedValueOnce(new TypeError("fetch failed"));
    await drain(fixture("xai", "grok-4"), {
      model: "grok-4",
      messages: [{ role: "user", content: "hi" }],
      requestReasoning,
      providerOptions: { provider: "xai", conversationId: "opaque" },
    });
    expect(mock).toHaveBeenCalledTimes(2);
    const path = requestReasoning ? "responses" : "chat/completions";
    expect(mock.mock.calls.map(([url]) => url)).toEqual([
      `https://api.x.ai/v1/${path}`,
      `https://us-east-1.api.x.ai/v1/${path}`,
    ]);
    for (const [, options] of mock.mock.calls) {
      expect(options.headers["x-grok-conv-id"]).toBe("opaque");
      expect(JSON.parse(options.body).model).toBe("grok-4");
    }
  },
);

test.each([undefined, 0, 20])(
  "xAI Responses retains cache reads %s",
  async (count) => {
    const records: import("../trace.js").ProviderTraceEvent[] = [];
    const mock = transport(true);
    mock.mockResolvedValueOnce({
      ok: true,
      status: 200,
      body: OpenRouterTestFixture.createSseStream([
        `data: ${JSON.stringify({ type: "response.completed", response: { status: "completed", usage: { input_tokens: 30, output_tokens: 1, total_tokens: 31, input_tokens_details: { cached_tokens: count } } } })}\n\n`,
      ]),
    });
    await drain(fixture("xai", "grok-4"), {
      model: "grok-4",
      messages: [{ role: "user", content: "hi" }],
      requestReasoning: true,
      trace: traceIdentity,
      onTraceEvent: (event) => records.push(event),
    });
    const usage = records.filter(
      (event) => event.type === "provider_usage_reported",
    );
    expect(usage).toHaveLength(1);
    expect(usage[0]!.usage!.cacheReadInputTokens).toBe(count);
    expect(usage[0]!.usage!.totalTokens).toBe(31);
  },
);

test.each([
  [
    "anthropic/claude-sonnet-4.5",
    "1h",
    { cache_control: { type: "ephemeral", ttl: "1h" } },
  ],
  [
    "anthropic/claude-sonnet-4.6",
    "1h",
    { cache_control: { type: "ephemeral", ttl: "1h" } },
  ],
] as const)(
  "OpenRouter serializes checkpoint for %s",
  async (model, ttl, marker) => {
    const mock = transport();
    await drain(fixture("openrouter", model), {
      model,
      messages: [
        { role: "system", content: "stable" },
        { role: "user", content: "runtime" },
      ],
      cacheCheckpoint: { systemMessageIndex: 0, ...(ttl ? { ttl } : {}) },
    });
    const body = JSON.parse(mock.mock.calls[0][1].body);
    expect(body.model).toBe(model);
    expect(body.messages[0].content).toEqual([
      { type: "text", text: "stable", ...marker },
    ]);
    expect(body.messages[1].content).toBe("runtime");
  },
);

test("OpenRouter reports changed unknown route without rewriting the requested model", async () => {
  const records: import("../trace.js").ProviderTraceEvent[] = [];
  const mock = transport();
  mock.mockResolvedValueOnce({
    ok: true,
    status: 200,
    body: OpenRouterTestFixture.createSseStream([
      'data: {"id":"route","model":"unknown/upstream","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\n',
      "data: [DONE]\n\n",
    ]),
  });
  await drain(fixture("openrouter", "openai/gpt-4o", ["unknown/upstream"]), {
    model: "openai/gpt-4o",
    messages: [{ role: "user", content: "hi" }],
    trace: traceIdentity,
    onTraceEvent: (event) => records.push(event),
  });
  expect(JSON.parse(mock.mock.calls[0][1].body)).toMatchObject({
    model: "openai/gpt-4o",
    models: ["unknown/upstream"],
  });
  expect(records).toContainEqual(
    expect.objectContaining({
      type: "provider_response_metadata",
      actualModel: "unknown/upstream",
    }),
  );
});

test("Gemini cache reference coexists with thinking and signed tool history using the configured model", async () => {
  const mock = transport();
  await drain(fixture("gemini", "gemini-3.1-pro-preview"), {
    model: "",
    requestReasoning: true,
    providerOptions: {
      provider: "gemini",
      cachedContent: "cachedContents/opaque",
    },
    messages: [
      {
        role: "assistant",
        content: "",
        toolCalls: [
          {
            id: "call",
            thoughtSignature: "signature",
            function: { name: "lookup", arguments: {} },
          },
        ],
      },
      {
        role: "tool",
        content: "",
        toolResults: [
          { toolCallId: "call", toolName: "lookup", content: "result" },
        ],
      },
    ],
  });
  const body = JSON.parse(mock.mock.calls[0][1].body);
  expect(body.model).toBe("gemini-3.1-pro-preview");
  expect(body.cached_content).toBeUndefined();
  expect(body.extra_body.google).toEqual({
    cached_content: "cachedContents/opaque",
    thinking_config: { include_thoughts: true },
  });
  expect(
    body.messages[0].tool_calls[0].extra_content.google.thought_signature,
  ).toBe("signature");
});

test.each(["expired", "model mismatch"])(
  "Gemini surfaces %s resource rejection without replay",
  async (message) => {
    const mock = transport();
    mock.mockResolvedValueOnce({
      ok: false,
      status: 400,
      text: async () => JSON.stringify({ error: { message } }),
    });
    await expect(
      drain(fixture("gemini", "gemini-2.5-flash"), {
        model: "gemini-2.5-flash",
        messages: [{ role: "user", content: "hi" }],
        providerOptions: {
          provider: "gemini",
          cachedContent: "cachedContents/opaque",
        },
      }),
    ).rejects.toThrow(message);
    expect(mock).toHaveBeenCalledTimes(1);
  },
);

test.each([undefined, 0, 20])(
  "Gemini native usage retains cache reads %s",
  async (count) => {
    const records: import("../trace.js").ProviderTraceEvent[] = [];
    const mock = transport();
    mock.mockResolvedValueOnce({
      ok: true,
      status: 200,
      body: OpenRouterTestFixture.createSseStream([
        `data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: "stop" }], usage_metadata: { prompt_token_count: 30, candidates_token_count: 1, total_token_count: 31, cached_content_token_count: count } })}\n\n`,
        "data: [DONE]\n\n",
      ]),
    });
    await drain(fixture("gemini", "gemini-2.5-flash"), {
      model: "gemini-2.5-flash",
      messages: [{ role: "user", content: "hi" }],
      trace: traceIdentity,
      onTraceEvent: (event) => records.push(event),
    });
    const usage = records.filter(
      (event) => event.type === "provider_usage_reported",
    );
    expect(usage).toHaveLength(1);
    expect(usage[0]!.usage!.cacheReadInputTokens).toBe(count);
    expect(usage[0]!.usage!.totalTokens).toBe(31);
  },
);

test("OpenRouter capability queries retain the caller-selected model among route candidates", () => {
  const provider = fixture("openrouter", "anthropic/claude-sonnet-4.6", [
    "anthropic/claude-sonnet-4.6",
  ]);
  expect(
    provider.getCapabilities("unknown/model").features?.promptCaching,
  ).toMatchObject({
    support: "unknown",
    mechanisms: [],
    controls: ["sessionId"],
  });
});

test("Gemini rejects a cache reference on an undocumented model before I/O", async () => {
  const mock = transport();
  await expect(
    drain(fixture("gemini", "unknown/model"), {
      model: "unknown/model",
      messages: [{ role: "user", content: "hi" }],
      providerOptions: {
        provider: "gemini",
        cachedContent: "cachedContents/opaque",
      },
    }),
  ).rejects.toThrow("documented Gemini caching model");
  expect(mock).not.toHaveBeenCalled();
});

test("OpenRouter Claude requires explicit caching and OpenAI checkpoints stay unverified", async () => {
  expect(
    fixture("openrouter", "anthropic/claude-sonnet-4.6").getCapabilities()
      .features?.promptCaching,
  ).toMatchObject({
    support: "supported",
    mechanisms: ["checkpoint"],
  });
  const model = "openai/gpt-5.6";
  const provider = fixture("openrouter", model);
  expect(provider.getCapabilities().features?.promptCaching.mechanisms).toEqual(
    ["implicit"],
  );
  const mock = transport();
  for (const ttl of [undefined, "1h"] as const) {
    await expect(
      drain(provider, {
        model,
        messages: [{ role: "system", content: "stable" }],
        cacheCheckpoint: { systemMessageIndex: 0, ...(ttl ? { ttl } : {}) },
      }),
    ).rejects.toThrow(
      "OpenAI Chat Completions checkpoints and TTL controls are unverified; omit the checkpoint",
    );
  }
  expect(mock).not.toHaveBeenCalled();
});

test("OpenRouter reports upstream changes for an unchanged model", async () => {
  const model = "openai/gpt-4o";
  const records: import("../trace.js").ProviderTraceEvent[] = [];
  const mock = transport();
  mock.mockResolvedValueOnce({
    ok: true,
    status: 200,
    body: OpenRouterTestFixture.createSseStream([
      ...["upstream-a", "upstream-b"].map(
        (provider) =>
          `data: ${JSON.stringify({ model, provider, choices: [{ delta: { content: "ok" } }] })}\n\n`,
      ),
      "data: [DONE]\n\n",
    ]),
  });
  await drain(fixture("openrouter", model), {
    model,
    messages: [{ role: "user", content: "hi" }],
    trace: traceIdentity,
    onTraceEvent: (event) => records.push(event),
  });
  expect(
    records
      .filter(
        (event) =>
          event.type === "provider_response_metadata" && event.upstreamProvider,
      )
      .map(
        (event) =>
          event.type === "provider_response_metadata" && [
            event.actualModel,
            event.upstreamProvider,
          ],
      ),
  ).toEqual([
    [model, "upstream-a"],
    [model, "upstream-b"],
  ]);
});

test("OpenRouter rejects undocumented dotted Claude checkpoint models before I/O", async () => {
  const mock = transport();
  const model = "anthropic/claude-sonnet-4.99";
  const provider = fixture("openrouter", model);
  expect(provider.getCapabilities().features?.promptCaching).toMatchObject({
    support: "unknown",
    mechanisms: [],
  });
  await expect(
    drain(provider, {
      model,
      messages: [{ role: "system", content: "stable" }],
      cacheCheckpoint: { systemMessageIndex: 0 },
    }),
  ).rejects.toThrow("checkpoint");
  expect(mock).not.toHaveBeenCalled();
});

test("Cloudflare undocumented models retain unknown cache eligibility", () => {
  expect(
    fixture("cloudflare", "cf/unknown/model").getCapabilities().features
      ?.promptCaching,
  ).toMatchObject({
    support: "unknown",
    mechanisms: [],
    controls: ["sessionAffinity"],
  });
});

test.each([
  ["bedrock"],
  ["amazon-bedrock", "google-vertex"],
  ["anthropic", "amazon-bedrock"],
])(
  "OpenRouter pinned non-native order %j keeps cache eligibility unknown",
  async (...order) => {
    const mock = transport();
    const model = "anthropic/claude-sonnet-4.6";
    const provider = fixture("openrouter", model, undefined, {
      order,
      allowFallbacks: false,
    });
    expect(provider.getCapabilities().features?.promptCaching).toEqual({
      support: "unknown",
      mechanisms: [],
      controls: ["sessionId"],
      readTokens: "supported",
      writeTokens: "supported",
    });
    await expect(
      drain(provider, {
        model,
        messages: [{ role: "system", content: "stable" }],
        cacheCheckpoint: { systemMessageIndex: 0 },
      }),
    ).rejects.toThrow("checkpoint");
    expect(mock).not.toHaveBeenCalled();
  },
);

test.each([false, true])(
  "OpenRouter omits empty systems with checkpoint=%s",
  async (checkpoint) => {
    const mock = transport();
    const model = "anthropic/claude-sonnet-4.6";
    await drain(fixture("openrouter", model), {
      model,
      messages: [
        { role: "system", content: " " },
        { role: "system", content: "stable" },
        { role: "system", content: "" },
        { role: "user", content: "runtime" },
      ],
      ...(checkpoint ? { cacheCheckpoint: { systemMessageIndex: 1 } } : {}),
    });
    const body = JSON.parse(mock.mock.calls[0][1].body);
    expect(body.messages).toEqual([
      {
        role: "system",
        content: checkpoint
          ? [
              {
                type: "text",
                text: "stable",
                cache_control: { type: "ephemeral" },
              },
            ]
          : "stable",
      },
      { role: "user", content: "runtime" },
    ]);
  },
);

test("OpenRouter rejects an empty checkpoint boundary before I/O", async () => {
  const mock = transport();
  const model = "anthropic/claude-sonnet-4.6";
  await expect(
    drain(fixture("openrouter", model), {
      model,
      messages: [{ role: "system", content: " " }],
      cacheCheckpoint: { systemMessageIndex: 0 },
    }),
  ).rejects.toThrow("nonempty");
  expect(mock).not.toHaveBeenCalled();
});
