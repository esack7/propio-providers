import { createProvider } from "../factory.js";
import type { ChatRequest } from "../types.js";
import { ProviderInvalidRequestError } from "../types.js";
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
