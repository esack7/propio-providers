import assert from "node:assert/strict";
import {
  createProvider,
  type ToolCallsStreamEvent,
  type ChatMessage,
} from "@propio-ai/providers";

export async function verifyReplay() {
  for (const type of ["openai", "meta"] as const) {
    const items = [
      { type: "reasoning", id: "r", encrypted_content: "opaque-private" },
      {
        type: "function_call",
        id: "item-a",
        call_id: "call-a",
        name: "lookup",
        arguments: '{"query":"unique-payload-a"}',
        status: "completed",
      },
      ...(type === "meta"
        ? [
            {
              type: "message",
              id: "m",
              role: "assistant",
              phase: "commentary",
              content: [{ type: "output_text", text: "Checking" }],
            },
          ]
        : []),
      {
        type: "function_call",
        id: "item-b",
        call_id: "call-b",
        name: "lookup",
        arguments: '{ "query" : "b" }',
        status: "completed",
        custom: "retained",
      },
    ];
    let input: unknown;
    globalThis.fetch = async (_url, init) => {
      input = JSON.parse(String(init?.body)).input;
      return new Response(
        [
          ...items.map((item, output_index) => ({
            type: "response.output_item.done",
            output_index,
            item,
          })),
          { type: "response.completed", response: { status: "completed" } },
        ]
          .map((event) => `data: ${JSON.stringify(event)}\n\n`)
          .join(""),
      );
    };
    const provider = createProvider({
      name: type,
      type,
      apiKey: "synthetic",
      defaultModel: "fixture",
      models: [{ name: "fixture", key: "fixture", contextWindowTokens: 4096 }],
    });
    let tools: ToolCallsStreamEvent | undefined;
    for await (const event of provider.streamChat({
      model: "fixture",
      messages: [{ role: "user", content: "lookup" }],
    })) {
      if ("type" in event && event.type === "tool_calls") tools = event;
      assert.ok(
        !JSON.stringify(event).includes("opaque-private") ||
          ("type" in event && event.type === "tool_calls"),
      );
    }
    assert.ok(tools);
    assert.equal(JSON.parse(tools.reasoningContent!).version, 1);
    const saved = JSON.stringify(tools);
    assert.equal(saved.split("unique-payload-a").length - 1, 1);
    for (const reasoningContent of [
      JSON.parse(saved).reasoningContent,
      JSON.stringify(items),
    ]) {
      const messages: ChatMessage[] = [
        {
          role: "assistant",
          content: "",
          toolCalls: tools.toolCalls,
          reasoningContent,
        },
      ];
      for await (const _event of provider.streamChat({
        model: "fixture",
        messages,
      })) {
        /* drain */
      }
      assert.deepEqual(input, items);
    }
  }
}
