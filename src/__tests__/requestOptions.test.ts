const anthropicCreate = jest.fn();
const bedrockSend = jest.fn();
const ollamaChat = jest.fn();
const converseCommand = jest.fn().mockImplementation((input) => ({ input }));
jest.unstable_mockModule("@anthropic-ai/sdk", () => ({
  default: class {
    messages = { create: anthropicCreate };
    static APIError = class extends Error {};
  },
}));
jest.unstable_mockModule("@aws-sdk/client-bedrock-runtime", () => ({
  BedrockRuntimeClient: class {
    send = bedrockSend;
  },
  ConverseStreamCommand: converseCommand,
}));
jest.unstable_mockModule("ollama", () => ({
  Ollama: class {
    chat = ollamaChat;
  },
}));
let createProvider: typeof import("../factory.js").createProvider;
beforeAll(async () => {
  ({ createProvider } = await import("../factory.js"));
});
import type { ChatRequest } from "../types.js";
import {
  ProviderInvalidRequestError,
  ProviderRateLimitError,
} from "../types.js";
import {
  requestOptionFields,
  validateRequestOptions,
} from "../internal/requestOptions.js";

const request: ChatRequest = {
  model: "gpt-5.5",
  messages: [{ role: "user", content: "Hi" }],
  tools: [
    {
      type: "function",
      function: {
        name: "lookup",
        description: "Lookup",
        parameters: { type: "object" },
      },
    },
  ],
};
async function consume(input: ChatRequest) {
  const provider = createProvider({
    name: "fixture",
    type: "openai",
    apiKey: "fixture",
    models: [
      { name: "Fixture", key: request.model, contextWindowTokens: 8192 },
    ],
    defaultModel: request.model,
  });
  for await (const _event of provider.streamChat(input)) {
    /* drain */
  }
}

describe("request controls", () => {
  test.each([0, -1, 1.5, NaN, Infinity])(
    "rejects invalid output limit %s before I/O",
    async (maxOutputTokens) => {
      const fetch = jest.spyOn(globalThis, "fetch");
      try {
        await expect(
          consume({ ...request, maxOutputTokens }),
        ).rejects.toBeInstanceOf(ProviderInvalidRequestError);
        expect(fetch).not.toHaveBeenCalled();
      } finally {
        fetch.mockRestore();
      }
    },
  );

  test("rejects absent named tools and mismatched or arbitrary extension fields", async () => {
    await expect(
      consume({ ...request, toolChoice: { name: "missing" } }),
    ).rejects.toThrow("request.tools");
    await expect(
      consume({
        ...request,
        providerOptions: { provider: "ollama", keepAlive: 30 },
      }),
    ).rejects.toThrow("must be openai");
    await expect(
      consume({
        ...request,
        providerOptions: { provider: "openai", model: "replacement" } as never,
      }),
    ).rejects.toThrow("only accepts");
  });

  test.each(["messages", "responses", "chat_completions"] as const)(
    "maps named choice and output limit on %s",
    (transport) => {
      const fields = requestOptionFields(
        { ...request, toolChoice: { name: "lookup" }, maxOutputTokens: 200 },
        transport,
      );
      expect(
        fields[transport === "responses" ? "max_output_tokens" : "max_tokens"],
      ).toBe(200);
      expect(JSON.stringify(fields.tool_choice)).toContain("lookup");
      expect(requestOptionFields(request, transport)).toEqual({});
    },
  );

  test.each(["gemini", "openrouter", "xai", "cloudflare"] as const)(
    "%s controls reach Chat Completions",
    async (type) => {
      const fetch = jest
        .spyOn(globalThis, "fetch")
        .mockResolvedValue(
          new Response(
            'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}\n\ndata: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            { status: 200 },
          ),
        );
      try {
        const provider = createProvider({
          name: type,
          type,
          apiKey: "fixture",
          accountId: "fixture",
          models: [
            { name: "Fixture", key: "fixture", contextWindowTokens: 8192 },
          ],
          defaultModel: "fixture",
        });
        for await (const _event of provider.streamChat({
          ...request,
          model: "fixture",
          toolChoice: { name: "lookup" },
          maxOutputTokens: 200,
          providerOptions: { provider: type, temperature: 0.5 },
        })) {
          /* drain */
        }
        const body = JSON.parse(fetch.mock.calls[0][1]?.body as string);
        expect(body).toMatchObject({
          tool_choice: { type: "function", function: { name: "lookup" } },
          max_tokens: 200,
          temperature: 0.5,
        });
      } finally {
        fetch.mockRestore();
      }
    },
  );

  test("Responses controls reach the submitted payload", async () => {
    const fetch = jest.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response("data: [DONE]\n\n", {
        status: 200,
        headers: { "content-type": "text/event-stream" },
      }),
    );
    try {
      await consume({
        ...request,
        toolChoice: "required",
        maxOutputTokens: 200,
      });
      const body = JSON.parse(fetch.mock.calls[0][1]?.body as string);
      expect(body).toMatchObject({
        tool_choice: "required",
        max_output_tokens: 200,
      });
    } finally {
      fetch.mockRestore();
    }
  });

  test("unsupported explicit controls fail before ChatGPT token acquisition", async () => {
    const getAccessToken = jest.fn(async () => "fixture");
    const provider = createProvider(
      {
        name: "plan",
        type: "openai",
        auth: { mode: "chatgpt", accountId: "selected" },
        models: [
          { name: "Fixture", key: request.model, contextWindowTokens: 8192 },
        ],
        defaultModel: request.model,
      },
      undefined,
      undefined,
      false,
      undefined,
      { openAiCredentialSource: () => ({ getAccessToken }) },
    );
    await expect(
      (async () => {
        for await (const _event of provider.streamChat({
          ...request,
          maxOutputTokens: 100,
        })) {
          /* drain */
        }
      })(),
    ).rejects.toThrow("not supported");
    expect(getAccessToken).not.toHaveBeenCalled();
    expect(() =>
      validateRequestOptions(
        { ...request, toolChoice: "required" },
        "ollama",
        "ollama_chat",
      ),
    ).toThrow("not supported");
  });
});

async function drain(stream: AsyncIterable<unknown>) {
  for await (const _event of stream) {
    /* drain */
  }
}
function sdkProvider(
  type: "anthropic" | "bedrock" | "ollama",
  model = "fixture",
) {
  return createProvider({
    name: type,
    type,
    apiKey: "fixture",
    region: "us-east-1",
    models: [{ name: model, key: model, contextWindowTokens: 8192 }],
    defaultModel: model,
  });
}
async function* emptyStream() {}

describe("SDK request controls through the factory", () => {
  beforeEach(() => {
    jest.clearAllMocks();
    anthropicCreate.mockImplementation(async () => emptyStream());
    bedrockSend.mockImplementation(async () => ({ stream: emptyStream() }));
    ollamaChat.mockImplementation(async () => emptyStream());
  });
  test.each([
    ["required", { type: "any" }],
    [{ name: "lookup" }, { type: "tool", name: "lookup" }],
    ["none", { type: "none" }],
  ] as const)("Anthropic serializes %s", async (toolChoice, expected) => {
    await drain(
      sdkProvider("anthropic").streamChat({
        ...request,
        model: "fixture",
        toolChoice,
        maxOutputTokens: 200,
        providerOptions: { provider: "anthropic", temperature: 0.5 },
      }),
    );
    expect(anthropicCreate).toHaveBeenCalledTimes(1);
    expect(anthropicCreate.mock.calls[0][0]).toMatchObject({
      max_tokens: 200,
      tool_choice: expected,
      temperature: 0.5,
    });
  });
  test.each([
    ["required", { any: {} }],
    [{ name: "lookup" }, { tool: { name: "lookup" } }],
  ] as const)("Bedrock serializes %s", async (toolChoice, expected) => {
    await drain(
      sdkProvider("bedrock").streamChat({
        ...request,
        model: "fixture",
        toolChoice,
        maxOutputTokens: 200,
        providerOptions: { provider: "bedrock", temperature: 0.5 },
      }),
    );
    expect(bedrockSend).toHaveBeenCalledTimes(1);
    expect(converseCommand.mock.calls[0][0]).toMatchObject({
      toolConfig: { toolChoice: expected },
      inferenceConfig: { maxTokens: 200, temperature: 0.5 },
    });
  });
  test("Ollama serializes output limit and residency", async () => {
    await drain(
      sdkProvider("ollama").streamChat({
        ...request,
        model: "fixture",
        maxOutputTokens: 200,
        providerOptions: { provider: "ollama", keepAlive: 30 },
      }),
    );
    expect(ollamaChat).toHaveBeenCalledTimes(1);
    expect(ollamaChat.mock.calls[0][0]).toMatchObject({
      options: { num_predict: 200 },
      keep_alive: 30,
    });
  });
  test.each(["bedrock", "ollama"] as const)(
    "%s rejects invalid options before SDK I/O",
    async (type) => {
      await expect(
        drain(
          sdkProvider(type).streamChat({
            ...request,
            maxOutputTokens: 0,
          }),
        ),
      ).rejects.toThrow("positive safe integer");
      await expect(
        drain(
          sdkProvider(type).streamChat({
            ...request,
            providerOptions: { provider: "openai", temperature: 0.5 },
          }),
        ),
      ).rejects.toThrow(`must be ${type}`);
      expect(bedrockSend).not.toHaveBeenCalled();
      expect(ollamaChat).not.toHaveBeenCalled();
    },
  );
  test("Bedrock rejects none with tool continuation history before I/O", async () => {
    await expect(
      drain(
        sdkProvider("bedrock").streamChat({
          ...request,
          toolChoice: "none",
          messages: [
            {
              role: "assistant",
              content: "",
              toolCalls: [
                { id: "call", function: { name: "lookup", arguments: {} } },
              ],
            },
            { role: "tool", content: "result", toolCallId: "call" },
          ],
        }),
      ),
    ).rejects.toThrow("not supported by Bedrock Converse");
    expect(bedrockSend).not.toHaveBeenCalled();
  });
  test("Anthropic rejects thinking budget and forced reasoning choices before I/O", async () => {
    const provider = sdkProvider("anthropic", "claude-sonnet-4-5");
    await expect(
      drain(
        provider.streamChat({
          ...request,
          model: "claude-sonnet-4-5",
          requestReasoning: true,
          maxOutputTokens: 1,
        }),
      ),
    ).rejects.toThrow("thinking budget");
    await expect(
      drain(
        provider.streamChat({
          ...request,
          requestReasoning: true,
          toolChoice: "required",
        }),
      ),
    ).rejects.toThrow("forced toolChoice");
    expect(anthropicCreate).not.toHaveBeenCalled();
  });
});

describe("additional HTTP request paths", () => {
  test.each(["meta", "xai"] as const)(
    "%s controls reach Responses",
    async (type) => {
      const fetch = jest
        .spyOn(globalThis, "fetch")
        .mockResolvedValue(new Response("data: [DONE]\n\n", { status: 200 }));
      try {
        const provider = createProvider({
          name: type,
          type,
          apiKey: "fixture",
          models: [
            { name: "Fixture", key: "fixture", contextWindowTokens: 8192 },
          ],
          defaultModel: "fixture",
        });
        await drain(
          provider.streamChat({
            ...request,
            model: "fixture",
            requestReasoning: true,
            toolChoice: { name: "lookup" },
            maxOutputTokens: 200,
            providerOptions: { provider: type, temperature: 0.5 },
          }),
        );
        expect(fetch).toHaveBeenCalledTimes(1);
        expect(String(fetch.mock.calls[0][0])).toContain("responses");
        expect(
          JSON.parse(fetch.mock.calls[0][1]?.body as string),
        ).toMatchObject({
          tool_choice: { type: "function", name: "lookup" },
          max_output_tokens: 200,
          temperature: 0.5,
        });
      } finally {
        fetch.mockRestore();
      }
    },
  );
  test.each(["openai", "meta", "gemini"] as const)(
    "%s omits none without tools",
    async (type) => {
      const fetch = jest
        .spyOn(globalThis, "fetch")
        .mockResolvedValue(new Response("data: [DONE]\n\n", { status: 200 }));
      try {
        const provider = createProvider({
          name: type,
          type,
          apiKey: "fixture",
          models: [
            { name: "Fixture", key: "fixture", contextWindowTokens: 8192 },
          ],
          defaultModel: "fixture",
        });
        await drain(
          provider.streamChat({
            ...request,
            tools: undefined,
            toolChoice: "none",
          }),
        );
        const body = JSON.parse(fetch.mock.calls[0][1]?.body as string);
        expect(body).not.toHaveProperty("tools");
        expect(body).not.toHaveProperty("tool_choice");
      } finally {
        fetch.mockRestore();
      }
    },
  );
  test.each(["required", { name: "lookup" }] as const)(
    "OpenRouter preserves forced choice %j through persistent rate limits",
    async (toolChoice) => {
      const fetch = jest.spyOn(globalThis, "fetch").mockImplementation(
        async () =>
          new Response(JSON.stringify({ error: { message: "busy" } }), {
            status: 429,
          }),
      );
      try {
        const provider = createProvider(
          {
            name: "router",
            type: "openrouter",
            apiKey: "fixture",
            models: [
              { name: "Fixture", key: "fixture", contextWindowTokens: 8192 },
            ],
            defaultModel: "fixture",
          },
          undefined,
          undefined,
          false,
          { maxRetries: 1, consecutive529Limit: 3 },
        );
        await expect(
          drain(provider.streamChat({ ...request, toolChoice })),
        ).rejects.toBeInstanceOf(ProviderRateLimitError);
        expect(fetch).toHaveBeenCalledTimes(2);
        const bodies = fetch.mock.calls.map((call) =>
          JSON.parse(call[1]?.body as string),
        );
        expect(bodies[0]).toMatchObject({
          tools: expect.any(Array),
          tool_choice:
            typeof toolChoice === "string"
              ? toolChoice
              : { type: "function", function: { name: "lookup" } },
        });
        expect(bodies[1]).toEqual(bodies[0]);
      } finally {
        fetch.mockRestore();
      }
    },
  );
  test.each([429, 503])(
    "OpenRouter %s final retry omits tools and auto choice",
    async (status) => {
      const fetch = jest
        .spyOn(globalThis, "fetch")
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ error: { message: "busy" } }), {
            status,
          }),
        )
        .mockResolvedValueOnce(
          new Response(
            `data: ${JSON.stringify({
              choices: [
                { delta: { content: "Recovered" }, finish_reason: "stop" },
              ],
            })}\n\ndata: [DONE]\n\n`,
            { status: 200 },
          ),
        );
      try {
        const provider = createProvider(
          {
            name: "router",
            type: "openrouter",
            apiKey: "fixture",
            models: [
              { name: "Fixture", key: "fixture", contextWindowTokens: 8192 },
            ],
            defaultModel: "fixture",
          },
          undefined,
          undefined,
          false,
          { maxRetries: 1, consecutive529Limit: 3 },
        );
        const events = [];
        for await (const event of provider.streamChat({
          ...request,
          toolChoice: "auto",
        })) {
          events.push(event);
        }
        expect(events).toContainEqual({
          type: "assistant_text",
          delta: "Recovered",
        });
        expect(fetch).toHaveBeenCalledTimes(2);
        const bodies = fetch.mock.calls.map((call) =>
          JSON.parse(call[1]?.body as string),
        );
        expect(bodies[0]).toMatchObject({
          tool_choice: "auto",
          tools: expect.any(Array),
        });
        expect(bodies[1]).not.toHaveProperty("tools");
        expect(bodies[1]).not.toHaveProperty("tool_choice");
      } finally {
        fetch.mockRestore();
      }
    },
  );
});
